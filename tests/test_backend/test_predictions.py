"""Tests for fraud prediction endpoints and ML artifact loading behavior."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.ml.model_loader import ModelLoader, get_model_loader
from app.ml.preprocessing import PreprocessingError
from app.services.prediction_service import classify_risk_level
from tests.test_backend.conftest import make_transaction_payload


def test_predict_returns_503_when_model_unavailable_without_persisting_transaction(
    client: TestClient,
) -> None:
    payload = make_transaction_payload(transaction_id="TXN_NO_MODEL")
    resp = client.post("/api/v1/predictions/predict", json=payload)
    assert resp.status_code == 503
    body = resp.json()
    assert body["success"] is False
    assert body["error_code"] == "MODEL_UNAVAILABLE"

    # Confirm no orphan transaction was persisted
    txn_list = client.get("/api/v1/transactions")
    assert txn_list.status_code == 200
    assert txn_list.json()["data"]["total"] == 0


def test_predict_inline_and_existing_transaction_with_real_model(
    client: TestClient,
    test_settings: Settings,
    trained_model_bundle: tuple[Path, Path],
) -> None:
    model_path, preproc_path = trained_model_bundle
    configured = test_settings.model_copy(
        update={
            "MODEL_ARTIFACT_PATH": str(model_path),
            "PREPROCESSOR_ARTIFACT_PATH": str(preproc_path),
        }
    )
    loader = ModelLoader(configured)
    client.app.dependency_overrides[get_model_loader] = lambda: loader  # type: ignore[union-attr]

    # 1. Inline prediction persists both transaction and prediction
    inline_payload = make_transaction_payload(
        transaction_id="TXN_PRED_INLINE",
        amount=320.0,
        seed_offset=2.5,
        actual_class=1,
    )
    pred_resp = client.post("/api/v1/predictions/predict", json=inline_payload)
    assert pred_resp.status_code == 201
    pred_body = pred_resp.json()
    assert pred_body["success"] is True
    pred_data = pred_body["data"]
    assert pred_data["transaction_id"] == "TXN_PRED_INLINE"
    assert pred_data["predicted_class"] in (0, 1)
    assert 0.0 <= pred_data["fraud_probability"] <= 1.0
    assert pred_data["risk_level"] in ("Low", "Medium", "High", "Critical")
    assert pred_data["classification"] in ("Fraudulent", "Legitimate")

    # 2. Existing transaction_id prediction
    txn_payload = make_transaction_payload(transaction_id="TXN_EXISTING_01", amount=15.0)
    assert client.post("/api/v1/transactions", json=txn_payload).status_code == 201
    existing_pred = client.post(
        "/api/v1/predictions/predict",
        json={"transaction_id": "TXN_EXISTING_01"},
    )
    assert existing_pred.status_code == 201
    pred_id = existing_pred.json()["data"]["id"]

    # 3. Missing transaction_id returns 404
    missing_pred = client.post(
        "/api/v1/predictions/predict",
        json={"transaction_id": "TXN_DOES_NOT_EXIST"},
    )
    assert missing_pred.status_code == 404
    assert missing_pred.json()["error_code"] == "TRANSACTION_NOT_FOUND"

    # 4. List & get prediction by ID
    list_resp = client.get("/api/v1/predictions?transaction_id=TXN_EXISTING_01")
    assert list_resp.status_code == 200
    assert list_resp.json()["data"]["total"] == 1

    get_resp = client.get(f"/api/v1/predictions/{pred_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["data"]["id"] == pred_id

    not_found = client.get("/api/v1/predictions/999999")
    assert not_found.status_code == 404
    assert not_found.json()["error_code"] == "PREDICTION_NOT_FOUND"


def test_risk_tier_classification_and_high_risk_monitoring_log_and_rollback(
    client: TestClient,
    test_settings: Settings,
    trained_model_bundle: tuple[Path, Path],
    monkeypatch,
) -> None:
    # Verify exact risk tier boundaries
    assert classify_risk_level(0.10, test_settings) == "Low"
    assert classify_risk_level(0.2999, test_settings) == "Low"
    assert classify_risk_level(0.30, test_settings) == "Medium"
    assert classify_risk_level(0.5999, test_settings) == "Medium"
    assert classify_risk_level(0.60, test_settings) == "High"
    assert classify_risk_level(0.8499, test_settings) == "High"
    assert classify_risk_level(0.85, test_settings) == "Critical"
    assert classify_risk_level(0.99, test_settings) == "Critical"

    model_path, preproc_path = trained_model_bundle
    configured = test_settings.model_copy(
        update={
            "MODEL_ARTIFACT_PATH": str(model_path),
            "PREPROCESSOR_ARTIFACT_PATH": str(preproc_path),
            "DEFAULT_DECISION_THRESHOLD": 0.30,
        }
    )
    loader = ModelLoader(configured)
    client.app.dependency_overrides[get_model_loader] = lambda: loader  # type: ignore[union-attr]

    # Force high probability -> Critical risk + HIGH_RISK_PREDICTION log
    monkeypatch.setattr(loader, "predict_fraud_probability", lambda **_kw: 0.92)
    resp = client.post(
        "/api/v1/predictions/predict",
        json=make_transaction_payload(transaction_id="TXN_CRIT_LOG", amount=999.0),
    )
    assert resp.status_code == 201
    data = resp.json()["data"]
    assert data["risk_level"] == "Critical"
    assert data["predicted_class"] == 1

    logs_resp = client.get("/api/v1/monitoring/logs?event_type=HIGH_RISK_PREDICTION")
    assert logs_resp.status_code == 200
    assert logs_resp.json()["data"]["total"] == 1
    assert logs_resp.json()["data"]["items"][0]["severity"] == "CRITICAL"

    # Verify preprocessing failure rolls back inline transaction atomically
    def _fail_preproc(**_kw):
        raise PreprocessingError("Simulated bad preprocessing")

    monkeypatch.setattr(loader, "predict_fraud_probability", _fail_preproc)
    fail_resp = client.post(
        "/api/v1/predictions/predict",
        json=make_transaction_payload(transaction_id="TXN_ROLLBACK_CHECK"),
    )
    assert fail_resp.status_code == 422
    assert fail_resp.json()["error_code"] == "PREPROCESSING_ERROR"

    txn_check = client.get("/api/v1/transactions?transaction_id=TXN_ROLLBACK_CHECK")
    assert txn_check.status_code == 200
    assert txn_check.json()["data"]["total"] == 0


@pytest.mark.asyncio
async def test_httpx_async_asgi_transport_prediction_flow(
    client: TestClient,
    test_settings: Settings,
    trained_model_bundle: tuple[Path, Path],
) -> None:
    model_path, preproc_path = trained_model_bundle
    configured = test_settings.model_copy(
        update={
            "MODEL_ARTIFACT_PATH": str(model_path),
            "PREPROCESSOR_ARTIFACT_PATH": str(preproc_path),
        }
    )
    loader = ModelLoader(configured)
    client.app.dependency_overrides[get_model_loader] = lambda: loader  # type: ignore[union-attr]

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=client.app),  # type: ignore[arg-type]
        base_url="http://testserver",
    ) as async_client:
        health = await async_client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["success"] is True

        pred = await async_client.post(
            "/api/v1/predictions/predict",
            json=make_transaction_payload(transaction_id="TXN_HTTPX_ASYNC"),
        )
        assert pred.status_code == 201
        assert pred.json()["data"]["transaction_id"] == "TXN_HTTPX_ASYNC"
