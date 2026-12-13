"""Service layer for ML fraud inference, risk tiering, and prediction persistence."""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import APIError, HTTP_422_STATUS
from app.ml.model_loader import ModelLoader, ModelUnavailableError
from app.ml.preprocessing import PreprocessingError
from app.models.model_version import ModelVersion
from app.models.monitoring_log import MonitoringLog
from app.models.prediction import Prediction
from app.schemas.prediction import PredictionRequest
from app.schemas.transaction import TransactionCreate
from app.services import transaction_service

logger = logging.getLogger("trusttraceai.services.prediction")

RiskLevel = Literal["Low", "Medium", "High", "Critical"]


def classify_risk_level(fraud_probability: float, settings: Settings) -> RiskLevel:
    """Map fraud probability into Low, Medium, High, or Critical risk tiers."""
    if fraud_probability < settings.LOW_RISK_THRESHOLD:
        return "Low"
    if fraud_probability < settings.MEDIUM_RISK_THRESHOLD:
        return "Medium"
    if fraud_probability < settings.HIGH_RISK_THRESHOLD:
        return "High"
    return "Critical"


def get_active_model_version(db: Session) -> ModelVersion | None:
    """Return the active ModelVersion row from MySQL if one is registered."""
    stmt = (
        select(ModelVersion)
        .where(ModelVersion.is_active.is_(True))
        .order_by(ModelVersion.created_at.desc(), ModelVersion.id.desc())
        .limit(1)
    )
    return db.execute(stmt).scalar_one_or_none()


def ensure_model_version_exists(
    db: Session,
    version_name: str,
    algorithm: str,
    model_path: str,
    threshold: float,
) -> ModelVersion:
    """Ensure a ModelVersion row exists for FK integrity on predictions and metrics."""
    stmt = select(ModelVersion).where(ModelVersion.version_name == version_name)
    existing = db.execute(stmt).scalar_one_or_none()
    if existing is not None:
        return existing

    record = ModelVersion(
        version_name=version_name,
        algorithm=algorithm,
        model_path=model_path,
        threshold=threshold,
        is_active=True,
    )
    db.add(record)
    db.flush()
    logger.info("Registered model version '%s' (%s) in model_versions.", version_name, algorithm)
    return record


def predict_transaction(
    db: Session,
    payload: PredictionRequest,
    model_loader: ModelLoader,
    settings: Settings | None = None,
) -> Prediction:
    """Run fraud inference using the loaded ML model and persist the prediction."""
    cfg = settings or get_settings()
    active_model = get_active_model_version(db)

    version_name = active_model.version_name if active_model else cfg.ACTIVE_MODEL_VERSION
    model_path_override = active_model.model_path if active_model else None
    model_path_str = (
        active_model.model_path
        if active_model
        else model_loader.settings.MODEL_ARTIFACT_PATH
    )
    threshold = active_model.threshold if active_model else cfg.DEFAULT_DECISION_THRESHOLD

    # Load model BEFORE mutating DB so unavailable models fail fast with 503
    try:
        artifact = model_loader.load_artifacts(model_path_override=model_path_override)
    except ModelUnavailableError as exc:
        logger.warning("Prediction rejected: %s", exc)
        raise APIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            message=str(exc),
            error_code="MODEL_UNAVAILABLE",
        ) from exc

    if active_model is None and artifact.default_threshold:
        threshold = artifact.default_threshold

    if payload.is_inline_transaction:
        txn_payload = TransactionCreate(
            transaction_id=payload.transaction_id,
            amount=payload.amount,  # type: ignore[arg-type]
            transaction_time=payload.transaction_time,  # type: ignore[arg-type]
            features=payload.features,  # type: ignore[arg-type]
            actual_class=payload.actual_class,
        )
        transaction = transaction_service.create_transaction(db, txn_payload, commit=False)
    else:
        assert payload.transaction_id is not None
        transaction = transaction_service.get_transaction_by_ref(db, payload.transaction_id)
        if transaction is None:
            raise APIError(
                status_code=status.HTTP_404_NOT_FOUND,
                message=f"Transaction '{payload.transaction_id}' was not found.",
                error_code="TRANSACTION_NOT_FOUND",
            )

    try:
        fraud_probability = model_loader.predict_fraud_probability(
            artifact=artifact,
            transaction_time=float(transaction.transaction_time),
            amount=float(transaction.amount),
            features=transaction.features,
        )
    except PreprocessingError as exc:
        db.rollback()
        raise APIError(
            status_code=HTTP_422_STATUS,
            message=str(exc),
            error_code="PREPROCESSING_ERROR",
        ) from exc
    except ModelUnavailableError as exc:
        db.rollback()
        raise APIError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            message=str(exc),
            error_code="MODEL_UNAVAILABLE",
        ) from exc

    predicted_class = 1 if fraud_probability >= threshold else 0
    risk_level = classify_risk_level(fraud_probability, cfg)

    ensure_model_version_exists(
        db=db,
        version_name=version_name,
        algorithm=artifact.algorithm,
        model_path=model_path_str,
        threshold=threshold,
    )

    prediction = Prediction(
        transaction_id=transaction.transaction_id,
        predicted_class=predicted_class,
        fraud_probability=round(fraud_probability, 6),
        risk_level=risk_level,
        model_version=version_name,
    )
    db.add(prediction)

    if risk_level in ("High", "Critical"):
        db.add(
            MonitoringLog(
                event_type="HIGH_RISK_PREDICTION",
                severity="CRITICAL" if risk_level == "Critical" else "WARNING",
                description=(
                    f"{risk_level} risk fraud prediction for transaction '{transaction.transaction_id}' "
                    f"(prob={fraud_probability:.4f}, model='{version_name}')."
                ),
                metric_value=round(fraud_probability, 6),
            )
        )

    db.commit()
    db.refresh(prediction)

    logger.info(
        "Scored transaction=%s class=%s prob=%.4f risk=%s model=%s",
        transaction.transaction_id,
        predicted_class,
        fraud_probability,
        risk_level,
        version_name,
    )
    return prediction


def list_predictions(
    db: Session,
    skip: int = 0,
    limit: int = 50,
    risk_level: str | None = None,
    predicted_class: int | None = None,
    model_version: str | None = None,
    transaction_id: str | None = None,
) -> tuple[list[Prediction], int]:
    """Return paginated predictions with optional filtering."""
    filters = []
    if risk_level is not None:
        filters.append(Prediction.risk_level == risk_level)
    if predicted_class is not None:
        filters.append(Prediction.predicted_class == predicted_class)
    if model_version is not None:
        filters.append(Prediction.model_version == model_version)
    if transaction_id is not None:
        filters.append(Prediction.transaction_id == transaction_id)

    count_stmt = select(func.count(Prediction.id)).where(*filters)
    total = int(db.execute(count_stmt).scalar_one())

    data_stmt = (
        select(Prediction)
        .where(*filters)
        .order_by(Prediction.prediction_timestamp.desc(), Prediction.id.desc())
        .offset(skip)
        .limit(limit)
    )
    items = list(db.execute(data_stmt).scalars().all())
    return items, total


def get_prediction_by_id(db: Session, prediction_id: int) -> Prediction:
    """Retrieve a single prediction record by primary key id or raise 404."""
    stmt = select(Prediction).where(Prediction.id == prediction_id)
    prediction = db.execute(stmt).scalar_one_or_none()
    if prediction is None:
        raise APIError(
            status_code=status.HTTP_404_NOT_FOUND,
            message=f"Prediction with id {prediction_id} was not found.",
            error_code="PREDICTION_NOT_FOUND",
        )
    return prediction
