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
from app.routers.prediction import router as prediction_router
from app.routers.transaction import router as transaction_router

logger = logging.getLogger("trusttraceai.main")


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
    application.include_router(api_v1_router)

    @application.get("/", tags=["Root"], summary="Service Root")
    async def root() -> dict[str, str]:
        """Provide basic service info and API documentation links."""
        return {
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "docs_url": "/docs",
            "health_url": f"{settings.API_V1_PREFIX}/health",
        }

    return application


app = create_app()

