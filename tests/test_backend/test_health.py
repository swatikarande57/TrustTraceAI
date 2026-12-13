"""Tests for root and health endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_root_endpoint(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["service"] == "TrustTraceAI"
    assert body["data"]["docs_url"] == "/docs"
    assert body["data"]["health_url"] == "/api/v1/health"


def test_health_liveness(client: TestClient) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["status"] == "healthy"
    assert body["data"]["environment"] == "test"


def test_database_health_connected(client: TestClient) -> None:
    response = client.get("/api/v1/health/database")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"]["connected"] is True
    assert body["data"]["status"] == "healthy"


def test_database_health_disconnected(client: TestClient, monkeypatch) -> None:
    from app.routers import health as health_router

    monkeypatch.setattr(
        health_router,
        "check_database_connection",
        lambda _db: {
            "status": "unhealthy",
            "connected": False,
            "dialect": "mysql",
            "database": "trusttraceai_db",
            "host": "localhost",
            "port": 3306,
            "server_version": None,
            "latency_ms": 5.0,
            "detail": "Unable to connect to MySQL database.",
        },
    )
    response = client.get("/api/v1/health/database")
    assert response.status_code == 503
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] == "DATABASE_UNAVAILABLE"
    assert body["data"]["connected"] is False
