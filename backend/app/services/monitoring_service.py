"""Service layer for operational, drift, and verified performance monitoring."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.security import APIError, HTTP_422_STATUS
from app.ml.preprocessing import CANONICAL_FEATURE_COLUMNS
from app.models.model_metrics import ModelMetrics
from app.models.monitoring_log import MonitoringLog
from app.models.prediction import Prediction
from app.models.transaction import Transaction
from app.schemas.metrics import ModelMetricsResponse
from app.schemas.monitoring import (
    ActiveModelInfo,
    DriftReportResponse,
    FeatureDriftMetric,
    ModelPerformanceResponse,
    MonitoringOverviewResponse,
    PerformanceThresholds,
    PredictionDriftSummary,
)
from app.services import prediction_service

logger = logging.getLogger("trusttraceai.services.monitoring")

_MIN_DRIFT_LIVE_SAMPLES = 10
_MIN_PREDICTION_DRIFT_SAMPLES = 20


def get_monitoring_overview(db: Session) -> MonitoringOverviewResponse:
    """Aggregate real-time transaction, prediction, risk tier, and alert counts from MySQL."""
    total_txns = int(db.execute(select(func.count(Transaction.id))).scalar_one())
    verified_txns = int(
        db.execute(
            select(func.count(Transaction.id)).where(Transaction.actual_class.is_not(None))
        ).scalar_one()
    )
    verified_fraud = int(
        db.execute(
            select(func.count(Transaction.id)).where(Transaction.actual_class == 1)
        ).scalar_one()
    )
    verified_legit = int(
        db.execute(
            select(func.count(Transaction.id)).where(Transaction.actual_class == 0)
        ).scalar_one()
    )

    total_preds = int(db.execute(select(func.count(Prediction.id))).scalar_one())
    pred_fraud = int(
        db.execute(
            select(func.count(Prediction.id)).where(Prediction.predicted_class == 1)
        ).scalar_one()
    )
    pred_legit = int(
        db.execute(
            select(func.count(Prediction.id)).where(Prediction.predicted_class == 0)
        ).scalar_one()
    )
    avg_prob_raw = db.execute(select(func.avg(Prediction.fraud_probability))).scalar_one()
    avg_prob = round(float(avg_prob_raw), 6) if avg_prob_raw is not None else None
    fraud_rate = round(pred_fraud / total_preds, 6) if total_preds > 0 else 0.0

    risk_distribution = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
    risk_rows = db.execute(
        select(Prediction.risk_level, func.count(Prediction.id)).group_by(Prediction.risk_level)
    ).all()
    for level, count in risk_rows:
        if level in risk_distribution:
            risk_distribution[level] = int(count)

    active_model = prediction_service.get_active_model_version(db)
    latest_metric = db.execute(
        select(ModelMetrics).order_by(ModelMetrics.evaluated_at.desc(), ModelMetrics.id.desc()).limit(1)
    ).scalar_one_or_none()

    log_counts = {"INFO": 0, "WARNING": 0, "CRITICAL": 0}
    log_rows = db.execute(
        select(MonitoringLog.severity, func.count(MonitoringLog.id)).group_by(MonitoringLog.severity)
    ).all()
    for severity, count in log_rows:
        if severity in log_counts:
            log_counts[severity] = int(count)

    return MonitoringOverviewResponse(
        total_transactions=total_txns,
        verified_transactions=verified_txns,
        unverified_transactions=total_txns - verified_txns,
        verified_fraud_count=verified_fraud,
        verified_legitimate_count=verified_legit,
        total_predictions=total_preds,
        predicted_fraud_count=pred_fraud,
        predicted_legitimate_count=pred_legit,
        fraud_prediction_rate=fraud_rate,
        average_fraud_probability=avg_prob,
        risk_distribution=risk_distribution,
        active_model_version=active_model.version_name if active_model is not None else None,
        active_model=(
            ActiveModelInfo.model_validate(active_model)
            if active_model is not None
            else None
        ),
        latest_metrics=(
            ModelMetricsResponse.model_validate(latest_metric)
            if latest_metric is not None
            else None
        ),
        monitoring_log_counts=log_counts,
    )


def list_monitoring_logs(
    db: Session,
    skip: int = 0,
    limit: int = 50,
    severity: Literal["INFO", "WARNING", "CRITICAL"] | None = None,
    event_type: str | None = None,
) -> tuple[list[MonitoringLog], int]:
    """Return paginated MonitoringLog records filtered by severity and/or event_type."""
    filters = []
    if severity is not None:
        filters.append(MonitoringLog.severity == severity)
    if event_type is not None:
        filters.append(MonitoringLog.event_type == event_type)

    count_stmt = select(func.count(MonitoringLog.id)).where(*filters)
    total = int(db.execute(count_stmt).scalar_one())

    data_stmt = (
        select(MonitoringLog)
        .where(*filters)
        .order_by(MonitoringLog.created_at.desc(), MonitoringLog.id.desc())
        .offset(skip)
        .limit(limit)
    )
    items = list(db.execute(data_stmt).scalars().all())
    return items, total


def _calculate_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Calculate Population Stability Index (PSI) between reference and current numeric arrays."""
    ref_clean = reference[np.isfinite(reference)]
    cur_clean = current[np.isfinite(current)]
    if ref_clean.size == 0 or cur_clean.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref_clean, quantiles))

    if edges.size < 2:
        # Constant reference feature: 0 drift if current matches constant, else high shift
        return 0.0 if np.allclose(cur_clean, ref_clean[0]) else 1.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_clean, bins=edges)
    cur_counts, _ = np.histogram(cur_clean, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / ref_clean.size, eps, None)
    cur_pct = np.clip(cur_counts / cur_clean.size, eps, None)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(psi, 0.0)


def _compute_prediction_drift(
    db: Session,
    ref_df: pd.DataFrame,
    window_size: int,
    psi_threshold: float,
    decision_threshold: float = 0.30,
) -> PredictionDriftSummary | None:
    """Compute prediction probability drift when real reference or historical baseline data exists."""
    recent_preds = list(
        db.execute(
            select(Prediction)
            .order_by(Prediction.prediction_timestamp.desc(), Prediction.id.desc())
            .limit(window_size)
        )
        .scalars()
        .all()
    )
    if len(recent_preds) < _MIN_PREDICTION_DRIFT_SAMPLES:
        return None

    cur_probs = np.asarray([float(p.fraud_probability) for p in recent_preds], dtype=float)
    cur_classes = np.asarray([int(p.predicted_class) for p in recent_preds], dtype=int)

    if "fraud_probability" in ref_df.columns:
        base_probs = ref_df["fraud_probability"].dropna().to_numpy(dtype=float)
        if base_probs.size < _MIN_PREDICTION_DRIFT_SAMPLES:
            return None
        base_rate = float(np.mean(base_probs >= decision_threshold))
    else:
        older_preds = list(
            db.execute(
                select(Prediction)
                .order_by(Prediction.prediction_timestamp.desc(), Prediction.id.desc())
                .offset(window_size)
                .limit(window_size * 2)
            )
            .scalars()
            .all()
        )
        if len(older_preds) < _MIN_PREDICTION_DRIFT_SAMPLES:
            return None
        base_probs = np.asarray([float(p.fraud_probability) for p in older_preds], dtype=float)
        base_rate = float(np.mean([int(p.predicted_class) for p in older_preds]))

    psi = _calculate_psi(base_probs, cur_probs)
    return PredictionDriftSummary(
        psi=round(psi, 6),
        baseline_mean_probability=round(float(np.mean(base_probs)), 6),
        current_mean_probability=round(float(np.mean(cur_probs)), 6),
        baseline_fraud_rate=round(base_rate, 6),
        current_fraud_rate=round(float(np.mean(cur_classes)), 6),
        drifted=psi >= psi_threshold,
    )


def compute_drift_report(
    db: Session,
    settings: Settings | None = None,
    window_size: int = 200,
    psi_threshold: float | None = None,
) -> DriftReportResponse:
    """Compare live MySQL transactions against the reference CSV using Population Stability Index."""
    cfg = settings or get_settings()
    threshold = psi_threshold if psi_threshold is not None else cfg.DRIFT_PSI_THRESHOLD

    ref_raw = cfg.DRIFT_REFERENCE_DATASET_PATH
    ref_path = cfg.resolve_project_path(ref_raw)
    root_resolved = PROJECT_ROOT.resolve()
    if not Path(ref_raw).is_absolute() and not ref_path.is_relative_to(root_resolved):
        raise APIError(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            message="Configured reference dataset path is outside the project root.",
            error_code="INVALID_DRIFT_CONFIGURATION",
        )

    if not ref_path.is_file():
        raise APIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            message=(
                f"Drift reference dataset not found at '{cfg.DRIFT_REFERENCE_DATASET_PATH}'. "
                "Generate or place the baseline reference dataset before running drift monitoring."
            ),
            error_code="DRIFT_REFERENCE_UNAVAILABLE",
        )

    try:
        ref_df = pd.read_csv(
            ref_path,
            usecols=lambda c: c in CANONICAL_FEATURE_COLUMNS or c == "fraud_probability",
        )
    except Exception as exc:
        raise APIError(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            message=f"Failed to read drift reference dataset: {type(exc).__name__}",
            error_code="DRIFT_DATA_ERROR",
        ) from exc

    if ref_df.empty:
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message="Drift reference dataset is empty.",
            error_code="DRIFT_DATA_UNAVAILABLE",
        )

    live_txns = list(
        db.execute(
            select(Transaction)
            .order_by(Transaction.created_at.desc(), Transaction.id.desc())
            .limit(window_size)
        )
        .scalars()
        .all()
    )
    if len(live_txns) < _MIN_DRIFT_LIVE_SAMPLES:
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message=(
                f"At least {_MIN_DRIFT_LIVE_SAMPLES} live transactions in MySQL are required "
                f"for drift monitoring (currently found {len(live_txns)})."
            ),
            error_code="INSUFFICIENT_LIVE_DATA",
        )

    live_rows: list[dict[str, float]] = []
    for txn in live_txns:
        row: dict[str, float] = {
            "Time": float(txn.transaction_time),
            "Amount": float(txn.amount),
        }
        if isinstance(txn.features, dict):
            for key, val in txn.features.items():
                row[str(key)] = float(val)
        live_rows.append(row)
    live_df = pd.DataFrame(live_rows)

    shared_features = [
        col
        for col in CANONICAL_FEATURE_COLUMNS
        if col in ref_df.columns and col in live_df.columns
    ]
    if not shared_features:
        raise APIError(
            status_code=HTTP_422_STATUS,
            message="Reference dataset does not share canonical features (Time, V1-V28, Amount) with live transactions.",
            error_code="DRIFT_SCHEMA_MISMATCH",
        )

    feature_metrics: list[FeatureDriftMetric] = []
    drifted_features: list[str] = []
    max_psi = 0.0

    for feat in shared_features:
        ref_vals = ref_df[feat].dropna().to_numpy(dtype=float)
        cur_vals = live_df[feat].dropna().to_numpy(dtype=float)
        if ref_vals.size == 0 or cur_vals.size == 0:
            continue

        psi = _calculate_psi(ref_vals, cur_vals)
        is_drifted = psi >= threshold
        if is_drifted:
            drifted_features.append(feat)
        if psi > max_psi:
            max_psi = psi

        feature_metrics.append(
            FeatureDriftMetric(
                feature=feat,
                psi=round(psi, 6),
                reference_mean=round(float(np.mean(ref_vals)), 6),
                current_mean=round(float(np.mean(cur_vals)), 6),
                reference_std=round(float(np.std(ref_vals)), 6),
                current_std=round(float(np.std(cur_vals)), 6),
                drifted=is_drifted,
            )
        )

    if not feature_metrics:
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message="No valid finite feature values available for drift calculation.",
            error_code="DRIFT_DATA_UNAVAILABLE",
        )

    pred_drift = _compute_prediction_drift(
        db,
        ref_df,
        window_size=window_size,
        psi_threshold=threshold,
        decision_threshold=cfg.DEFAULT_DECISION_THRESHOLD,
    )
    overall_drift = bool(drifted_features) or (pred_drift is not None and pred_drift.drifted)
    if pred_drift is not None and pred_drift.psi > max_psi:
        max_psi = pred_drift.psi

    severity: Literal["INFO", "WARNING", "CRITICAL"] = "INFO"
    if overall_drift:
        severity = "CRITICAL" if max_psi >= threshold * 1.5 else "WARNING"

    db.add(
        MonitoringLog(
            event_type="DATA_DRIFT",
            severity=severity,
            description=(
                f"Drift check across {len(feature_metrics)} features "
                f"(ref_n={len(ref_df)}, live_n={len(live_txns)}): "
                f"max_psi={max_psi:.4f}, drifted_features={len(drifted_features)}."
            ),
            metric_value=round(max_psi, 6),
        )
    )
    db.commit()

    return DriftReportResponse(
        reference_dataset=cfg.DRIFT_REFERENCE_DATASET_PATH,
        reference_sample_count=len(ref_df),
        current_sample_count=len(live_txns),
        psi_threshold=threshold,
        overall_drift_detected=overall_drift,
        max_psi=round(max_psi, 6),
        drifted_feature_count=len(drifted_features),
        drifted_features=drifted_features,
        features=feature_metrics,
        prediction_drift=pred_drift,
        checked_at=datetime.now(timezone.utc),
    )


def get_model_performance_history(
    db: Session,
    settings: Settings | None = None,
    model_version: str | None = None,
    limit: int = 20,
) -> ModelPerformanceResponse:
    """Return historical verified model performance snapshots and threshold alerts."""
    cfg = settings or get_settings()

    verified_count = int(
        db.execute(
            select(func.count(Transaction.id)).where(Transaction.actual_class.is_not(None))
        ).scalar_one()
    )

    filters = []
    if model_version is not None:
        filters.append(ModelMetrics.model_version == model_version)

    total_evaluations = int(
        db.execute(select(func.count(ModelMetrics.id)).where(*filters)).scalar_one()
    )
    recent_desc = list(
        db.execute(
            select(ModelMetrics)
            .where(*filters)
            .order_by(ModelMetrics.evaluated_at.desc(), ModelMetrics.id.desc())
            .limit(limit)
        )
        .scalars()
        .all()
    )

    # Order oldest -> newest so dashboard/API consumers can plot chronological trends
    history_items = [ModelMetricsResponse.model_validate(item) for item in reversed(recent_desc)]
    latest_snapshot = history_items[-1] if history_items else None

    alerts: list[str] = []
    if latest_snapshot is not None:
        pos_total = latest_snapshot.true_positives + latest_snapshot.false_negatives
        neg_total = latest_snapshot.true_negatives + latest_snapshot.false_positives
        if pos_total > 0 and latest_snapshot.recall_score < cfg.PERFORMANCE_ALERT_MIN_RECALL:
            alerts.append(
                f"Latest recall ({latest_snapshot.recall_score:.4f}) is below minimum threshold "
                f"({cfg.PERFORMANCE_ALERT_MIN_RECALL:.4f})."
            )
        if neg_total > 0 and latest_snapshot.false_positive_rate > cfg.PERFORMANCE_ALERT_MAX_FPR:
            alerts.append(
                f"Latest FPR ({latest_snapshot.false_positive_rate:.4f}) exceeds maximum threshold "
                f"({cfg.PERFORMANCE_ALERT_MAX_FPR:.4f})."
            )

    return ModelPerformanceResponse(
        model_version_filter=model_version,
        verified_transactions_count=verified_count,
        total_evaluations=total_evaluations,
        thresholds=PerformanceThresholds(
            min_recall=cfg.PERFORMANCE_ALERT_MIN_RECALL,
            max_fpr=cfg.PERFORMANCE_ALERT_MAX_FPR,
        ),
        latest_snapshot=latest_snapshot,
        degradation_alerts=alerts,
        history=history_items,
    )
