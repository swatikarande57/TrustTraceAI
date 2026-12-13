"""REST API endpoints for ML model evaluation metrics."""

from __future__ import annotations

from fastapi import APIRouter, Body, Depends, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import HTTP_422_STATUS, verify_api_key
from app.database.connection import get_db
from app.ml.model_loader import ModelLoader, get_model_loader
from app.schemas.common import ApiResponse, ErrorResponse
from app.schemas.metrics import (
    EvaluateMetricsRequest,
    ModelMetricsListResponse,
    ModelMetricsResponse,
)
from app.services import evaluation_service

router = APIRouter(
    prefix="/metrics",
    tags=["Evaluation"],
    dependencies=[Depends(verify_api_key)],
)


@router.get(
    "",
    response_model=ApiResponse[ModelMetricsListResponse],
    summary="List Model Evaluation Metrics",
    description="Retrieve paginated Precision, Recall, F1, FPR, PR-AUC, and confusion matrix snapshots.",
)
def list_metrics(
    skip: int = Query(default=0, ge=0, description="Number of records to skip."),
    limit: int = Query(default=50, ge=1, le=500, description="Max records to return."),
    model_version: str | None = Query(default=None, min_length=1, max_length=64),
    db: Session = Depends(get_db),
) -> ApiResponse[ModelMetricsListResponse]:
    """List persisted evaluation metric snapshots."""
    items, total = evaluation_service.list_metrics(
        db=db,
        skip=skip,
        limit=limit,
        model_version=model_version,
    )
    return ApiResponse(
        success=True,
        message="Evaluation metrics retrieved successfully.",
        data=ModelMetricsListResponse(
            total=total,
            skip=skip,
            limit=limit,
            items=[ModelMetricsResponse.model_validate(item) for item in items],
        ),
    )


@router.get(
    "/latest",
    response_model=ApiResponse[ModelMetricsResponse],
    responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    summary="Get Latest Model Metrics",
    description="Retrieve the most recent verified evaluation metrics snapshot.",
)
def get_latest_metrics(
    model_version: str | None = Query(default=None, min_length=1, max_length=64),
    db: Session = Depends(get_db),
) -> ApiResponse[ModelMetricsResponse]:
    """Fetch the latest evaluation snapshot from MySQL."""
    record = evaluation_service.get_latest_metrics(db=db, model_version=model_version)
    return ApiResponse(
        success=True,
        message="Latest evaluation metrics retrieved successfully.",
        data=ModelMetricsResponse.model_validate(record),
    )


@router.post(
    "/evaluate",
    response_model=ApiResponse[ModelMetricsResponse],
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        HTTP_422_STATUS: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Evaluate Model Performance",
    description=(
        "Compute Precision, Recall, F1-score, False Positive Rate, PR-AUC (from predicted "
        "probabilities), and Confusion Matrix against verified ground-truth labels and persist to MySQL."
    ),
)
def evaluate_model(
    payload: EvaluateMetricsRequest | None = Body(default=None),
    db: Session = Depends(get_db),
    model_loader: ModelLoader = Depends(get_model_loader),
    settings: Settings = Depends(get_settings),
) -> ApiResponse[ModelMetricsResponse]:
    """Run verified ground-truth evaluation and persist results in model_metrics."""
    request_payload = payload or EvaluateMetricsRequest()
    record = evaluation_service.evaluate_and_store_metrics(
        db=db,
        payload=request_payload,
        model_loader=model_loader,
        settings=settings,
    )
    return ApiResponse(
        success=True,
        message="Model evaluation completed and stored successfully.",
        data=ModelMetricsResponse.model_validate(record),
    )
