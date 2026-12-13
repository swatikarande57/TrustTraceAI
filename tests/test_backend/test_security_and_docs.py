"""Tests for OpenAPI documentation, tags, security headers, and API key enforcement."""

from __future__ import annotations

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings, get_settings


def test_openapi_tags_and_swagger_docs(client: TestClient) -> None:
    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200

    schema_resp = client.get("/openapi.json")
    assert schema_resp.status_code == 200
    spec = schema_resp.json()
    tag_names = [tag["name"] for tag in spec.get("tags", [])]
    for expected in ("Health", "Transactions", "Predictions", "Evaluation", "Monitoring"):
        assert expected in tag_names

    paths = spec["paths"]
    for endpoint in (
        "/api/v1/health",
        "/api/v1/health/database",
        "/api/v1/transactions",
        "/api/v1/transactions/{id}",
        "/api/v1/predictions/predict",
        "/api/v1/predictions",
        "/api/v1/predictions/{id}",
        "/api/v1/metrics",
        "/api/v1/metrics/latest",
        "/api/v1/metrics/evaluate",
        "/api/v1/monitoring/overview",
        "/api/v1/monitoring/logs",
        "/api/v1/monitoring/drift",
        "/api/v1/monitoring/model-performance",
    ):
        assert endpoint in paths


def test_security_headers_and_optional_api_key(
    client: TestClient,
    test_settings: Settings,
) -> None:
    health_resp = client.get("/api/v1/health")
    assert health_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert health_resp.headers["X-Frame-Options"] == "DENY"
    assert "X-Request-ID" in health_resp.headers

    # Enable API key protection cleanly via FastAPI dependency override
    secured_settings = test_settings.model_copy(
        update={
            "API_KEY_ENABLED": True,
            "API_KEY": SecretStr("test-secret-key"),
        }
    )
    client.app.dependency_overrides[get_settings] = lambda: secured_settings  # type: ignore[union-attr]

    unauth = client.get("/api/v1/transactions")
    assert unauth.status_code == 401
    assert unauth.json()["success"] is False
    assert unauth.json()["error_code"] == "INVALID_API_KEY"

    auth = client.get("/api/v1/transactions", headers={"X-API-Key": "test-secret-key"})
    assert auth.status_code == 200
