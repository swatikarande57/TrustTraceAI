"""REST API endpoints for ML fraud predictions."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Path, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import verify_api_key
from app.database.connection import get_db
from app.ml.model_loader import ModelLoader, get_model_loader
from app.schemas.prediction import (
    PredictionListResponse,
    PredictionRequest,
    PredictionResponse,
)
from app.services import prediction_service

router = APIRouter(
    prefix="/predictions",
    tags=["Predictions"],
    dependencies=[Depends(verify_api_key)],
)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Predict Fraud Probability",
    description=(
        "Score a transaction (either by existing transaction_id or inline features) "
        "using the loaded Joblib ML model and store the prediction in MySQL."
    ),
)
def predict_fraud(
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    model_loader: ModelLoader = Depends(get_model_loader),
    settings: Settings = Depends(get_settings),
) -> PredictionResponse:
    """Run fraud prediction on a transaction and persist the result."""
    record = prediction_service.predict_transaction(
        db=db,
        payload=payload,
        model_loader=model_loader,
        settings=settings,
    )
    return PredictionResponse.model_validate(record)


@router.get(
    "",
    response_model=PredictionListResponse,
    summary="List Predictions",
    description="Retrieve paginated fraud prediction records with optional filters.",
)
def list_predictions(
    skip: int = Query(default=0, ge=0, description="Number of records to skip."),
    limit: int = Query(default=50, ge=1, le=500, description="Max records to return."),
    risk_level: Literal["Low", "Medium", "High", "Critical"] | None = Query(default=None),
    predicted_class: int | None = Query(default=None, ge=0, le=1),
    model_version: str | None = Query(default=None, min_length=1, max_length=64),
    transaction_id: str | None = Query(default=None, min_length=1, max_length=64),
    db: Session = Depends(get_db),
) -> PredictionListResponse:
    """List persisted prediction records."""
    items, total = prediction_service.list_predictions(
        db=db,
        skip=skip,
        limit=limit,
        risk_level=risk_level,
        predicted_class=predicted_class,
        model_version=model_version,
        transaction_id=transaction_id,
    )
    return PredictionListResponse(
        total=total,
        skip=skip,
        limit=limit,
        items=[PredictionResponse.model_validate(item) for item in items],
    )


@router.get(
    "/{id}",
    response_model=PredictionResponse,
    summary="Get Prediction by ID",
    description="Retrieve a single fraud prediction record by numeric primary key ID.",
)
def get_prediction(
    id: int = Path(..., ge=1, description="Numeric primary key of the prediction."),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Fetch a prediction record by ID."""
    record = prediction_service.get_prediction_by_id(db, id)
    return PredictionResponse.model_validate(record)

