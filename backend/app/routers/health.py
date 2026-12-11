"""Health check endpoints for TrustTraceAI."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.connection import check_database_connection, get_db

router = APIRouter(prefix="/health", tags=["Health"])


class HealthCheckResponse(BaseModel):
    """Response schema for the service liveness endpoint."""

    status: str
    service: str
    version: str
    environment: str
    timestamp: datetime


class DatabaseHealthResponse(BaseModel):
    """Response schema for the MySQL database readiness endpoint."""

    status: str
    connected: bool
    dialect: str
    database: str | None
    host: str
    port: int | None
    server_version: str | None
    latency_ms: float
    detail: str
    timestamp: datetime


@router.get(
    "",
    response_model=HealthCheckResponse,
    summary="API Liveness Check",
    description="Verify that the TrustTraceAI FastAPI service is running and responsive.",
)
async def health_check(settings: Settings = Depends(get_settings)) -> HealthCheckResponse:
    """Return current API liveness status and service metadata."""
    return HealthCheckResponse(
        status="healthy",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.APP_ENV,
        timestamp=datetime.now(timezone.utc),
    )


@router.get(
    "/database",
    response_model=DatabaseHealthResponse,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": DatabaseHealthResponse,
            "description": "Database is unreachable or misconfigured.",
        }
    },
    summary="Database Connectivity Check",
    description="Verify MySQL 8 database connectivity, active schema, and query latency.",
)
def database_health_check(db: Session = Depends(get_db)) -> JSONResponse:
    """Execute a lightweight database probe and return connection diagnostics."""
    result = check_database_connection(db)
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    http_status = (
        status.HTTP_200_OK if result["connected"] else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return JSONResponse(status_code=http_status, content=result)
