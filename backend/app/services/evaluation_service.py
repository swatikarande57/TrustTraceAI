"""Service layer for computing and persisting verified ML evaluation metrics."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import status
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.security import APIError, HTTP_422_STATUS
from app.ml.model_loader import ModelLoader, ModelUnavailableError
from app.ml.preprocessing import CANONICAL_FEATURE_COLUMNS, PreprocessingError
from app.models.model_metrics import ModelMetrics
from app.models.model_version import ModelVersion
from app.models.monitoring_log import MonitoringLog
from app.models.prediction import Prediction
from app.models.transaction import Transaction
from app.schemas.metrics import EvaluateMetricsRequest
from app.services import prediction_service

logger = logging.getLogger("trusttraceai.services.evaluation")

_DISALLOWED_DATASET_KEYWORDS = (
    "undersampl",
    "oversampl",
    "smote",
    "resampled",
    "balanced",
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float | int]:
    """Compute Precision, Recall, F1, FPR, PR-AUC, and Confusion Matrix with zero-division safety."""
    if y_true.size == 0:
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message="Cannot evaluate metrics on an empty sample set.",
            error_code="EVALUATION_DATA_UNAVAILABLE",
        )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(val) for val in cm.ravel())

    precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    pos_count = int(np.sum(y_true == 1))
    neg_count = int(np.sum(y_true == 0))
    if pos_count == 0:
        pr_auc = 0.0
    elif neg_count == 0:
        pr_auc = 1.0
    else:
        pr_auc = float(average_precision_score(y_true, y_prob))

    pr_auc = float(min(max(pr_auc, 0.0), 1.0))

    return {
        "precision_score": round(precision, 6),
        "recall_score": round(recall, 6),
        "f1_score": round(f1, 6),
        "false_positive_rate": round(fpr, 6),
        "pr_auc": round(pr_auc, 6),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
    }


def _resolve_safe_dataset_path(dataset_path: str, settings: Settings) -> Path:
    """Resolve dataset_path inside PROJECT_ROOT and reject path traversal or resampled splits."""
    resolved = settings.resolve_project_path(dataset_path)
    root_resolved = PROJECT_ROOT.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message="Dataset path must stay within the project directory.",
            error_code="INVALID_DATASET_PATH",
        )

    lowered_name = resolved.name.lower()
    if any(keyword in lowered_name for keyword in _DISALLOWED_DATASET_KEYWORDS):
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message=(
                "Undersampled, oversampled, or balanced datasets are not permitted for evaluation. "
                "Provide an untouched imbalanced test dataset."
            ),
            error_code="INVALID_EVALUATION_DATASET",
        )

    if not resolved.is_file():
        raise APIError(
            status_code=status.HTTP_404_NOT_FOUND,
            message=f"Evaluation dataset not found at '{dataset_path}'.",
            error_code="EVALUATION_DATA_UNAVAILABLE",
        )
    return resolved


def _collect_database_evaluation_arrays(
    db: Session,
    target_version: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load latest verified predictions joined with Transaction.actual_class."""
    stmt = (
        select(
            Prediction.transaction_id,
            Prediction.predicted_class,
            Prediction.fraud_probability,
            Transaction.actual_class,
        )
        .join(Transaction, Prediction.transaction_id == Transaction.transaction_id)
        .where(
            Transaction.actual_class.is_not(None),
            Prediction.model_version == target_version,
        )
        .order_by(Prediction.prediction_timestamp.desc(), Prediction.id.desc())
    )
    rows = db.execute(stmt).all()
    if not rows:
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message=(
                f"No predictions with verified ground-truth labels (actual_class) found for "
                f"model version '{target_version}'."
            ),
            error_code="EVALUATION_DATA_UNAVAILABLE",
        )

    seen_txns: set[str] = set()
    y_true_list: list[int] = []
    y_pred_list: list[int] = []
    y_prob_list: list[float] = []

    for txn_id, pred_cls, prob, actual_cls in rows:
        if txn_id in seen_txns:
            continue
        seen_txns.add(txn_id)
        y_true_list.append(int(actual_cls))
        y_pred_list.append(int(pred_cls))
        y_prob_list.append(float(prob))

    return (
        np.asarray(y_true_list, dtype=int),
        np.asarray(y_pred_list, dtype=int),
        np.asarray(y_prob_list, dtype=float),
    )


def _evaluate_dataset_csv(
    db: Session,
    dataset_path: str,
    target_version: str,
    model_loader: ModelLoader,
    settings: Settings,
    model_path_override: str | None,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on an untouched imbalanced CSV dataset without training."""
    resolved_path = _resolve_safe_dataset_path(dataset_path, settings)

    try:
        artifact = model_loader.load_artifacts(model_path_override=model_path_override)
    except ModelUnavailableError as exc:
        raise APIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            message=str(exc),
            error_code="MODEL_UNAVAILABLE",
        ) from exc

    if artifact.default_threshold and model_path_override is None:
        threshold = artifact.default_threshold

    try:
        df = pd.read_csv(resolved_path)
    except Exception as exc:
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message=f"Failed to read evaluation CSV: {type(exc).__name__}",
            error_code="INVALID_EVALUATION_DATASET",
        ) from exc

    if df.empty:
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message="Evaluation dataset CSV is empty.",
            error_code="EVALUATION_DATA_UNAVAILABLE",
        )

    required_cols = [*CANONICAL_FEATURE_COLUMNS, "Class"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise APIError(
            status_code=HTTP_422_STATUS,
            message=f"Evaluation dataset is missing required columns: {missing}",
            error_code="INVALID_EVALUATION_DATASET",
        )

    if df["Class"].isna().any():
        raise APIError(
            status_code=HTTP_422_STATUS,
            message="Evaluation dataset 'Class' column contains missing values.",
            error_code="INVALID_EVALUATION_DATASET",
        )

    y_true = df["Class"].to_numpy(dtype=int)
    if not np.all(np.isin(y_true, [0, 1])):
        raise APIError(
            status_code=HTTP_422_STATUS,
            message="Evaluation dataset 'Class' column must contain only binary values (0 or 1).",
            error_code="INVALID_EVALUATION_DATASET",
        )

    # Guard against balanced/undersampled test sets masquerading as untouched test data
    fraud_ratio = float(np.mean(y_true == 1))
    if len(y_true) >= 50 and fraud_ratio > 0.20:
        raise APIError(
            status_code=status.HTTP_400_BAD_REQUEST,
            message=(
                f"Dataset fraud ratio ({fraud_ratio:.2%}) indicates a resampled/balanced split. "
                "Evaluation must use the untouched imbalanced test distribution."
            ),
            error_code="INVALID_EVALUATION_DATASET",
        )

    try:
        y_prob = model_loader.predict_fraud_probabilities_batch(artifact=artifact, raw_df=df)
    except PreprocessingError as exc:
        raise APIError(
            status_code=HTTP_422_STATUS,
            message=str(exc),
            error_code="PREPROCESSING_ERROR",
        ) from exc
    except ModelUnavailableError as exc:
        raise APIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            message=str(exc),
            error_code="MODEL_UNAVAILABLE",
        ) from exc

    y_pred = (y_prob >= threshold).astype(int)

    model_path_str = model_path_override or model_loader.settings.MODEL_ARTIFACT_PATH
    prediction_service.ensure_model_version_exists(
        db=db,
        version_name=target_version,
        algorithm=artifact.algorithm,
        model_path=model_path_str,
        threshold=threshold,
    )

    return y_true, y_pred, y_prob


def evaluate_and_store_metrics(
    db: Session,
    payload: EvaluateMetricsRequest,
    model_loader: ModelLoader,
    settings: Settings | None = None,
) -> ModelMetrics:
    """Evaluate predictions against ground-truth labels and persist a ModelMetrics snapshot."""
    cfg = settings or get_settings()
    active_model = prediction_service.get_active_model_version(db)
    target_version = (
        payload.model_version
        or (active_model.version_name if active_model is not None else cfg.ACTIVE_MODEL_VERSION)
    )

    if payload.source == "database":
        y_true, y_pred, y_prob = _collect_database_evaluation_arrays(db, target_version)
    else:
        assert payload.dataset_path is not None
        registered_model = db.execute(
            select(ModelVersion).where(ModelVersion.version_name == target_version)
        ).scalar_one_or_none()
        model_path_override = registered_model.model_path if registered_model is not None else None
        threshold = (
            registered_model.threshold
            if registered_model is not None
            else cfg.DEFAULT_DECISION_THRESHOLD
        )
        y_true, y_pred, y_prob = _evaluate_dataset_csv(
            db=db,
            dataset_path=payload.dataset_path,
            target_version=target_version,
            model_loader=model_loader,
            settings=cfg,
            model_path_override=model_path_override,
            threshold=threshold,
        )

    computed = compute_classification_metrics(y_true=y_true, y_pred=y_pred, y_prob=y_prob)
    record = ModelMetrics(model_version=target_version, **computed)
    db.add(record)

    # Record honest monitoring log if verified performance breaches thresholds
    pos_count = int(computed["true_positives"]) + int(computed["false_negatives"])
    neg_count = int(computed["true_negatives"]) + int(computed["false_positives"])
    recall_val = float(computed["recall_score"])
    fpr_val = float(computed["false_positive_rate"])

    if pos_count > 0 and recall_val < cfg.PERFORMANCE_ALERT_MIN_RECALL:
        db.add(
            MonitoringLog(
                event_type="PERFORMANCE_ALERT",
                severity="WARNING",
                description=(
                    f"Recall ({recall_val:.4f}) for model '{target_version}' fell below "
                    f"minimum threshold ({cfg.PERFORMANCE_ALERT_MIN_RECALL:.4f})."
                ),
                metric_value=recall_val,
            )
        )
    if neg_count > 0 and fpr_val > cfg.PERFORMANCE_ALERT_MAX_FPR:
        db.add(
            MonitoringLog(
                event_type="PERFORMANCE_ALERT",
                severity="WARNING",
                description=(
                    f"False Positive Rate ({fpr_val:.4f}) for model '{target_version}' exceeded "
                    f"maximum threshold ({cfg.PERFORMANCE_ALERT_MAX_FPR:.4f})."
                ),
                metric_value=fpr_val,
            )
        )

    db.add(
        MonitoringLog(
            event_type="MODEL_EVALUATION",
            severity="INFO",
            description=(
                f"Verified evaluation for '{target_version}' (source={payload.source}, "
                f"n={int(y_true.size)}): PR-AUC={float(computed['pr_auc']):.4f}, "
                f"Recall={recall_val:.4f}, Precision={float(computed['precision_score']):.4f}."
            ),
            metric_value=float(computed["pr_auc"]),
        )
    )

    db.commit()
    db.refresh(record)
    logger.info(
        "Evaluated model=%s source=%s n=%d pr_auc=%.4f recall=%.4f fpr=%.4f",
        target_version,
        payload.source,
        int(y_true.size),
        record.pr_auc,
        record.recall_score,
        record.false_positive_rate,
    )
    return record


def list_metrics(
    db: Session,
    skip: int = 0,
    limit: int = 50,
    model_version: str | None = None,
) -> tuple[list[ModelMetrics], int]:
    """Return paginated ModelMetrics evaluation snapshots."""
    filters = []
    if model_version is not None:
        filters.append(ModelMetrics.model_version == model_version)

    count_stmt = select(func.count(ModelMetrics.id)).where(*filters)
    total = int(db.execute(count_stmt).scalar_one())

    data_stmt = (
        select(ModelMetrics)
        .where(*filters)
        .order_by(ModelMetrics.evaluated_at.desc(), ModelMetrics.id.desc())
        .offset(skip)
        .limit(limit)
    )
    items = list(db.execute(data_stmt).scalars().all())
    return items, total


def get_latest_metrics(
    db: Session,
    model_version: str | None = None,
) -> ModelMetrics:
    """Return the most recent ModelMetrics snapshot or raise 404 if none exists."""
    stmt = select(ModelMetrics)
    if model_version is not None:
        stmt = stmt.where(ModelMetrics.model_version == model_version)
    stmt = stmt.order_by(ModelMetrics.evaluated_at.desc(), ModelMetrics.id.desc()).limit(1)

    record = db.execute(stmt).scalar_one_or_none()
    if record is None:
        scope = f" for model version '{model_version}'" if model_version else ""
        raise APIError(
            status_code=status.HTTP_404_NOT_FOUND,
            message=f"No evaluation metrics found{scope}.",
            error_code="METRICS_NOT_FOUND",
        )
    return record
