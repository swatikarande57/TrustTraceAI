"""FastAPI application entrypoint for TrustTraceAI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import APIRouter, FastAPI

from app.core.config import get_settings
from app.core.security import (
    SecurityHeadersMiddleware,
    configure_cors,
    configure_logging,
    register_exception_handlers,
)
from app.database.connection import engine
from app.routers.health import router as health_router
from app.routers.metrics import router as metrics_router
from app.routers.monitoring import router as monitoring_router
from app.routers.prediction import router as prediction_router
from app.routers.transaction import router as transaction_router
from app.schemas.common import ApiResponse

logger = logging.getLogger("trusttraceai.main")

OPENAPI_TAGS: list[dict[str, str]] = [
    {
        "name": "Health",
        "description": "Service liveness and MySQL 8 database connectivity checks.",
    },
    {
        "name": "Transactions",
        "description": "Validation, ingestion, retrieval, labeling, and deletion of anonymized transactions.",
    },
    {
        "name": "Predictions",
        "description": "ML fraud probability scoring, risk classification, and prediction history.",
    },
    {
        "name": "Evaluation",
        "description": "Verified ground-truth evaluation metrics (Precision, Recall, F1, FPR, PR-AUC, Confusion Matrix).",
    },
    {
        "name": "Monitoring",
        "description": "Operational overview, monitoring logs, PSI drift analysis, and historical model performance.",
    },
]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage startup and shutdown lifecycle events."""
    settings = get_settings()
    logger.info(
        "Starting %s v%s in '%s' environment.",
        settings.APP_NAME,
        settings.APP_VERSION,
        settings.APP_ENV,
    )
    yield
    engine.dispose()
    logger.info("Shutting down %s and disposing database connection pool.", settings.APP_NAME)


def create_app() -> FastAPI:
    """Application factory that configures FastAPI, middleware, routers, and handlers."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)

    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "AI-Powered Credit Card Fraud Detection & Model Monitoring System. "
            "Provides REST APIs for transaction ingestion, ML fraud scoring, "
            "model evaluation, and drift monitoring."
        ),
        openapi_tags=OPENAPI_TAGS,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    configure_cors(application, settings)
    application.add_middleware(SecurityHeadersMiddleware)
    register_exception_handlers(application)

    api_v1_router = APIRouter(prefix=settings.API_V1_PREFIX)
    api_v1_router.include_router(health_router)
    api_v1_router.include_router(transaction_router)
    api_v1_router.include_router(prediction_router)
    api_v1_router.include_router(metrics_router)
    api_v1_router.include_router(monitoring_router)
    application.include_router(api_v1_router)

    @application.get(
        "/",
        tags=["Health"],
        response_model=ApiResponse[dict[str, str]],
        summary="Service Root",
    )
    async def root() -> ApiResponse[dict[str, str]]:
        """Provide basic service info and API documentation links."""
        return ApiResponse(
            success=True,
            message=f"{settings.APP_NAME} REST API is running.",
            data={
                "service": settings.APP_NAME,
                "version": settings.APP_VERSION,
                "docs_url": "/docs",
                "health_url": f"{settings.API_V1_PREFIX}/health",
            },
        )

    return application


app = create_app()

