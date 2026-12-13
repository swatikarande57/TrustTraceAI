"""FastAPI router package for TrustTraceAI endpoints."""

from app.routers.health import router as health_router
from app.routers.metrics import router as metrics_router
from app.routers.monitoring import router as monitoring_router
from app.routers.prediction import router as prediction_router
from app.routers.transaction import router as transaction_router

__all__ = [
    "health_router",
    "metrics_router",
    "monitoring_router",
    "prediction_router",
    "transaction_router",
]

