"""Security utilities, CORS setup, logging protection, and exception handling."""

from __future__ import annotations

import hmac
import logging
import re
import time
import uuid
from contextvars import ContextVar
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import SecretStr
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from app.core.config import Settings, get_settings

logger = logging.getLogger("trusttraceai.security")

HTTP_422_STATUS: int = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)

_DEFAULT_ERROR_CODES: dict[int, str] = {
    status.HTTP_400_BAD_REQUEST: "BAD_REQUEST",
    status.HTTP_401_UNAUTHORIZED: "UNAUTHORIZED",
    status.HTTP_403_FORBIDDEN: "FORBIDDEN",
    status.HTTP_404_NOT_FOUND: "RESOURCE_NOT_FOUND",
    status.HTTP_409_CONFLICT: "CONFLICT",
    HTTP_422_STATUS: "VALIDATION_ERROR",
    status.HTTP_500_INTERNAL_SERVER_ERROR: "INTERNAL_SERVER_ERROR",
    status.HTTP_503_SERVICE_UNAVAILABLE: "SERVICE_UNAVAILABLE",
}


class APIError(HTTPException):
    """Structured HTTP exception carrying a machine-readable error_code."""

    def __init__(
        self,
        status_code: int,
        message: str,
        error_code: str,
        data: object | None = None,
    ) -> None:
        self.message = message
        self.error_code = error_code
        self.data = data
        super().__init__(status_code=status_code, detail=message)

# ContextVar tracks per-request correlation ID across logs and error responses
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
_SECRET_URL_PATTERN = re.compile(r"(mysql\+pymysql://[^:]+:)([^@]+)(@)")


class RequestContextFilter(logging.Filter):
    """Inject correlation request_id and scrub accidental credentials from logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get()
        if isinstance(record.msg, str):
            record.msg = _SECRET_URL_PATTERN.sub(r"\1***\3", record.msg)
        return True


def configure_logging(log_level: str = "INFO") -> None:
    """Configure application-wide structured logging with secret scrubbing."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | req=%(request_id)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not root_logger.handlers:
        handler = logging.StreamHandler()
        root_logger.addHandler(handler)

    context_filter = RequestContextFilter()
    for handler in root_logger.handlers:
        handler.setLevel(numeric_level)
        handler.setFormatter(formatter)
        # Avoid attaching duplicate filters on repeated app creation (e.g. tests)
        if not any(isinstance(f, RequestContextFilter) for f in handler.filters):
            handler.addFilter(context_filter)


def configure_cors(app: FastAPI, settings: Settings) -> None:
    """Attach CORS middleware with explicit allowed origins."""
    allow_all = "*" in settings.CORS_ORIGINS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=not allow_all,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
    )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach defensive HTTP security headers and request correlation metadata."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_ctx.set(req_id)
        start_time = time.perf_counter()

        try:
            response = await call_next(request)
        finally:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            request_id_ctx.reset(token)

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Cache-Control"] = "no-store"
        return response


async def verify_api_key(
    api_key: str | None = Security(_API_KEY_HEADER),
    settings: Settings = Depends(get_settings),
) -> None:
    """Optional API key guard controlled by settings.API_KEY_ENABLED."""
    if not settings.API_KEY_ENABLED:
        return

    raw_expected = settings.API_KEY
    expected_key = (
        raw_expected.get_secret_value()
        if isinstance(raw_expected, SecretStr)
        else str(raw_expected)
    )
    if not expected_key or not api_key or not hmac.compare_digest(api_key, expected_key):
        raise APIError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            message="Invalid or missing API key.",
            error_code="INVALID_API_KEY",
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers that prevent leaking internal server errors."""

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": err.get("msg", "Invalid value"),
                "type": err.get("type", "validation_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=HTTP_422_STATUS,
            content={
                "success": False,
                "message": "Request validation failed.",
                "error_code": "VALIDATION_ERROR",
                "details": sanitized_errors,
            },
        )

    @app.exception_handler(APIError)
    async def api_error_handler(
        request: Request,
        exc: APIError,
    ) -> JSONResponse:
        payload: dict[str, object] = {
            "success": False,
            "message": exc.message,
            "error_code": exc.error_code,
        }
        if exc.data is not None:
            payload["data"] = exc.data
        return JSONResponse(status_code=exc.status_code, content=payload)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        if isinstance(exc.detail, dict):
            message = str(exc.detail.get("message") or exc.detail.get("detail") or "HTTP error")
            error_code = str(
                exc.detail.get("error_code")
                or _DEFAULT_ERROR_CODES.get(exc.status_code, "HTTP_ERROR")
            )
        else:
            message = str(exc.detail) if exc.detail else "HTTP error"
            error_code = _DEFAULT_ERROR_CODES.get(exc.status_code, "HTTP_ERROR")

        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "message": message,
                "error_code": error_code,
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled internal error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "message": "An unexpected error occurred while processing your request.",
                "error_code": "INTERNAL_SERVER_ERROR",
            },
        )

