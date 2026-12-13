"""Tests for transaction CRUD, validation, filtering, pagination, and ground-truth labeling."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.test_backend.conftest import make_pca_features, make_transaction_payload


def test_create_get_list_patch_and_delete_transaction(client: TestClient) -> None:
    payload = make_transaction_payload(transaction_id="TXN_TEST_001", amount=250.50)
    create_resp = client.post("/api/v1/transactions", json=payload)
    assert create_resp.status_code == 201
    created_body = create_resp.json()
    assert created_body["success"] is True
    record = created_body["data"]
    assert record["transaction_id"] == "TXN_TEST_001"
    assert record["amount"] == 250.50
    assert record["actual_class"] is None
    record_id = record["id"]

    # Duplicate transaction_id returns 409
    dup_resp = client.post("/api/v1/transactions", json=payload)
    assert dup_resp.status_code == 409
    assert dup_resp.json()["success"] is False
    assert dup_resp.json()["error_code"] == "TRANSACTION_ALREADY_EXISTS"

    # Get by ID
    get_resp = client.get(f"/api/v1/transactions/{record_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["data"]["transaction_id"] == "TXN_TEST_001"

    # Update actual_class via PATCH
    patch_resp = client.patch(
        f"/api/v1/transactions/{record_id}/actual-class",
        json={"actual_class": 1},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["data"]["actual_class"] == 1

    # Add second transaction for pagination & filters
    second = make_transaction_payload(transaction_id="TXN_TEST_002", amount=25.00, actual_class=0)
    assert client.post("/api/v1/transactions", json=second).status_code == 201

    list_resp = client.get("/api/v1/transactions?min_amount=100&actual_class=1")
    assert list_resp.status_code == 200
    list_data = list_resp.json()["data"]
    assert list_data["total"] == 1
    assert list_data["items"][0]["transaction_id"] == "TXN_TEST_001"

    # Pagination
    paged = client.get("/api/v1/transactions?skip=1&limit=1")
    assert paged.status_code == 200
    assert paged.json()["data"]["total"] == 2
    assert len(paged.json()["data"]["items"]) == 1

    # Invalid amount filter range returns 400
    bad_range = client.get("/api/v1/transactions?min_amount=500&max_amount=100")
    assert bad_range.status_code == 400
    assert bad_range.json()["error_code"] == "INVALID_FILTER_RANGE"

    # Delete returns 204 No Content
    del_resp = client.delete(f"/api/v1/transactions/{record_id}")
    assert del_resp.status_code == 204
    assert del_resp.content == b""

    # Verify deleted
    missing_resp = client.get(f"/api/v1/transactions/{record_id}")
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error_code"] == "TRANSACTION_NOT_FOUND"


def test_transaction_validation_blocks_sensitive_card_fields_and_bad_features(
    client: TestClient,
) -> None:
    # Sensitive payment key rejected
    features_with_cvv = make_pca_features()
    features_with_cvv["cvv"] = 123
    bad_payload = {
        "amount": 50.0,
        "transaction_time": 100.0,
        "features": features_with_cvv,
    }
    resp_cvv = client.post("/api/v1/transactions", json=bad_payload)
    assert resp_cvv.status_code == 422
    assert resp_cvv.json()["success"] is False
    assert resp_cvv.json()["error_code"] == "VALIDATION_ERROR"

    # Missing PCA feature rejected
    incomplete = make_pca_features()
    del incomplete["V28"]
    resp_missing = client.post(
        "/api/v1/transactions",
        json={"amount": 50.0, "transaction_time": 100.0, "features": incomplete},
    )
    assert resp_missing.status_code == 422

    # Negative amount rejected
    resp_neg = client.post(
        "/api/v1/transactions",
        json=make_transaction_payload(amount=-10.0),
    )
    assert resp_neg.status_code == 422
