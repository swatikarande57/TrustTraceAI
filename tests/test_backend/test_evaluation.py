"""Tests for model evaluation endpoints (Precision, Recall, F1, FPR, PR-AUC, Confusion Matrix)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.ml.model_loader import ModelLoader, get_model_loader
from app.ml.preprocessing import CANONICAL_FEATURE_COLUMNS
from app.models.model_version import ModelVersion
from app.models.prediction import Prediction
from app.models.transaction import Transaction
from app.services import evaluation_service
from tests.test_backend.conftest import make_pca_features


def test_metrics_empty_and_evaluate_without_data(client: TestClient) -> None:
    list_resp = client.get("/api/v1/metrics")
    assert list_resp.status_code == 200
    assert list_resp.json()["data"]["total"] == 0

    latest_resp = client.get("/api/v1/metrics/latest")
    assert latest_resp.status_code == 404
    assert latest_resp.json()["error_code"] == "METRICS_NOT_FOUND"

    eval_resp = client.post("/api/v1/metrics/evaluate", json={})
    assert eval_resp.status_code == 400
    assert eval_resp.json()["error_code"] == "EVALUATION_DATA_UNAVAILABLE"


def test_evaluate_database_verified_predictions_and_confusion_matrix(
    client: TestClient,
    db_session: Session,
) -> None:
    db_session.add(
        ModelVersion(
            version_name="v3.0.0",
            algorithm="LogisticRegression",
            model_path="models/version_3/model.joblib",
            threshold=0.5,
            is_active=True,
        )
    )
    db_session.flush()

    # Create 5 verified transactions covering TP, FP, TN, FN + 1 unverified (ignored)
    samples = [
        ("TXN_TP", 1, 1, 0.92),
        ("TXN_FP", 0, 1, 0.75),
        ("TXN_TN_1", 0, 0, 0.10),
        ("TXN_TN_2", 0, 0, 0.05),
        ("TXN_FN", 1, 0, 0.35),
        ("TXN_UNVERIFIED", None, 1, 0.99),
    ]
    for txn_id, actual, pred_cls, prob in samples:
        db_session.add(
            Transaction(
                transaction_id=txn_id,
                amount=100.0,
                transaction_time=10.0,
                features=make_pca_features(),
                actual_class=actual,
            )
        )
        db_session.flush()
        db_session.add(
            Prediction(
                transaction_id=txn_id,
                predicted_class=pred_cls,
                fraud_probability=prob,
                risk_level="High" if pred_cls == 1 else "Low",
                model_version="v3.0.0",
            )
        )
    db_session.commit()

    eval_resp = client.post("/api/v1/metrics/evaluate", json={"source": "database"})
    assert eval_resp.status_code == 201
    data = eval_resp.json()["data"]
    assert data["model_version"] == "v3.0.0"
    assert data["sample_count"] == 5  # Unverified row excluded
    assert data["true_positives"] == 1
    assert data["false_positives"] == 1
    assert data["true_negatives"] == 2
    assert data["false_negatives"] == 1
    assert data["precision_score"] == pytest.approx(0.5, rel=1e-4)
    assert data["recall_score"] == pytest.approx(0.5, rel=1e-4)
    assert data["f1_score"] == pytest.approx(0.5, rel=1e-4)
    assert data["false_positive_rate"] == pytest.approx(1 / 3, rel=1e-4)
    assert 0.0 < data["pr_auc"] <= 1.0
    assert data["confusion_matrix"] == {
        "true_negatives": 2,
        "false_positives": 1,
        "false_negatives": 1,
        "true_positives": 1,
    }

    latest_resp = client.get("/api/v1/metrics/latest")
    assert latest_resp.status_code == 200
    assert latest_resp.json()["data"]["id"] == data["id"]

    list_resp = client.get("/api/v1/metrics?model_version=v3.0.0")
    assert list_resp.status_code == 200
    assert list_resp.json()["data"]["total"] == 1


def test_evaluate_dataset_csv_and_reject_undersampled_or_traversal(
    client: TestClient,
    test_settings: Settings,
    trained_model_bundle: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, preproc_path = trained_model_bundle
    configured = test_settings.model_copy(
        update={
            "MODEL_ARTIFACT_PATH": str(model_path),
            "PREPROCESSOR_ARTIFACT_PATH": str(preproc_path),
        }
    )
    loader = ModelLoader(configured)
    monkeypatch.setattr(evaluation_service, "PROJECT_ROOT", tmp_path)
    client.app.dependency_overrides[get_settings] = lambda: configured  # type: ignore[union-attr]
    client.app.dependency_overrides[get_model_loader] = lambda: loader  # type: ignore[union-attr]

    # Build a realistic imbalanced test CSV (100 rows, 4% fraud)
    rng = np.random.default_rng(7)
    data = rng.normal(0.0, 1.0, size=(100, len(CANONICAL_FEATURE_COLUMNS)))
    data[:, 0] = rng.uniform(0.0, 10000.0, size=100)
    data[:, -1] = rng.uniform(5.0, 300.0, size=100)
    df = pd.DataFrame(data, columns=list(CANONICAL_FEATURE_COLUMNS))
    df["Class"] = 0
    df.loc[:3, "Class"] = 1
    df.loc[:3, "V1"] = 3.8
    csv_path = tmp_path / "untouched_test.csv"
    df.to_csv(csv_path, index=False)

    resp = client.post(
        "/api/v1/metrics/evaluate",
        json={"source": "dataset", "dataset_path": str(csv_path)},
    )
    assert resp.status_code == 201
    assert resp.json()["data"]["sample_count"] == 100

    # Reject undersampled filename
    under_csv = tmp_path / "test_undersampled.csv"
    df.to_csv(under_csv, index=False)
    bad_name = client.post(
        "/api/v1/metrics/evaluate",
        json={"source": "dataset", "dataset_path": str(under_csv)},
    )
    assert bad_name.status_code == 400
    assert bad_name.json()["error_code"] == "INVALID_EVALUATION_DATASET"

    # Reject balanced (50% fraud) dataset even if unnamed as undersampled
    bal_df = df.copy()
    bal_df.loc[:49, "Class"] = 1
    bal_csv = tmp_path / "suspicious_test.csv"
    bal_df.to_csv(bal_csv, index=False)
    bad_dist = client.post(
        "/api/v1/metrics/evaluate",
        json={"source": "dataset", "dataset_path": str(bal_csv)},
    )
    assert bad_dist.status_code == 400
    assert bad_dist.json()["error_code"] == "INVALID_EVALUATION_DATASET"

    # Reject path traversal outside PROJECT_ROOT
    traversal = client.post(
        "/api/v1/metrics/evaluate",
        json={"source": "dataset", "dataset_path": "../../outside.csv"},
    )
    assert traversal.status_code == 400
    assert traversal.json()["error_code"] == "INVALID_DATASET_PATH"
