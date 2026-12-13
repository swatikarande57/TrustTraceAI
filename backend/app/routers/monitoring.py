"""REST API endpoints for operational, drift, and model performance monitoring."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import HTTP_422_STATUS, verify_api_key
from app.database.connection import get_db
from app.schemas.common import ApiResponse, ErrorResponse
from app.schemas.monitoring import (
    DriftReportResponse,
    ModelPerformanceResponse,
    MonitoringLogListResponse,
    MonitoringLogResponse,
    MonitoringOverviewResponse,
)
from app.services import monitoring_service

router = APIRouter(
    prefix="/monitoring",
    tags=["Monitoring"],
    dependencies=[Depends(verify_api_key)],
)


@router.get(
    "/overview",
    response_model=ApiResponse[MonitoringOverviewResponse],
    summary="Monitoring Overview",
    description=(
        "Retrieve real-time transaction volume, verified label counts, fraud prediction "
        "distribution, risk-tier breakdown, and alert counts from MySQL."
    ),
)
def get_monitoring_overview(
    db: Session = Depends(get_db),
) -> ApiResponse[MonitoringOverviewResponse]:
    """Return operational monitoring overview aggregated from MySQL tables."""
    overview = monitoring_service.get_monitoring_overview(db)
    return ApiResponse(
        success=True,
        message="Monitoring overview retrieved successfully.",
        data=overview,
    )


@router.get(
    "/logs",
    response_model=ApiResponse[MonitoringLogListResponse],
    summary="List Monitoring Logs",
    description="Retrieve paginated monitoring and drift alert logs with optional severity filtering.",
)
def list_monitoring_logs(
    skip: int = Query(default=0, ge=0, description="Number of records to skip."),
    limit: int = Query(default=50, ge=1, le=500, description="Max records to return."),
    severity: Literal["INFO", "WARNING", "CRITICAL"] | None = Query(default=None),
    event_type: str | None = Query(default=None, min_length=1, max_length=64),
    db: Session = Depends(get_db),
) -> ApiResponse[MonitoringLogListResponse]:
    """List persisted monitoring logs from MySQL."""
    items, total = monitoring_service.list_monitoring_logs(
        db=db,
        skip=skip,
        limit=limit,
        severity=severity,
        event_type=event_type,
    )
    return ApiResponse(
        success=True,
        message="Monitoring logs retrieved successfully.",
        data=MonitoringLogListResponse(
            total=total,
            skip=skip,
            limit=limit,
            items=[MonitoringLogResponse.model_validate(item) for item in items],
        ),
    )


@router.get(
    "/drift",
    response_model=ApiResponse[DriftReportResponse],
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        HTTP_422_STATUS: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Run Feature & Prediction Drift Check",
    description=(
        "Compute Population Stability Index (PSI) comparing recent live MySQL transactions "
        "against the configured reference dataset and log results in monitoring_logs."
    ),
)
def check_drift(
    window_size: int = Query(
        default=200,
        ge=10,
        le=5000,
        description="Number of most recent live transactions to evaluate.",
    ),
    threshold: float | None = Query(
        default=None,
        gt=0.0,
        description="Optional PSI drift threshold override (defaults to DRIFT_PSI_THRESHOLD).",
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ApiResponse[DriftReportResponse]:
    """Run real PSI-based drift detection against reference data and live MySQL records."""
    report = monitoring_service.compute_drift_report(
        db=db,
        settings=settings,
        window_size=window_size,
        psi_threshold=threshold,
    )
    return ApiResponse(
        success=True,
        message="Drift analysis completed successfully.",
        data=report,
    )


@router.get(
    "/model-performance",
    response_model=ApiResponse[ModelPerformanceResponse],
    summary="Get Historical Model Performance",
    description=(
        "Retrieve historical verified Precision, Recall, F1-score, FPR, and PR-AUC snapshots "
        "alongside threshold degradation alerts (never calculated without verified ground truth)."
    ),
)
def get_model_performance(
    model_version: str | None = Query(default=None, min_length=1, max_length=64),
    limit: int = Query(default=20, ge=1, le=200, description="Max historical snapshots to return."),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ApiResponse[ModelPerformanceResponse]:
    """Retrieve historical verified performance trends from model_metrics."""
    performance = monitoring_service.get_model_performance_history(
        db=db,
        settings=settings,
        model_version=model_version,
        limit=limit,
    )
    return ApiResponse(
        success=True,
        message="Model performance history retrieved successfully.",
        data=performance,
    )
