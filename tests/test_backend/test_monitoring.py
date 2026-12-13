"""Tests for monitoring overview, logs, PSI drift detection, and performance history."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.ml.preprocessing import CANONICAL_FEATURE_COLUMNS
from app.models.model_version import ModelVersion
from app.models.monitoring_log import MonitoringLog
from app.models.prediction import Prediction
from app.models.transaction import Transaction
from tests.test_backend.conftest import make_pca_features, make_transaction_payload


def test_monitoring_overview_and_logs(client: TestClient, db_session: Session) -> None:
    empty_overview = client.get("/api/v1/monitoring/overview")
    assert empty_overview.status_code == 200
    assert empty_overview.json()["data"]["total_transactions"] == 0
    assert empty_overview.json()["data"]["average_fraud_probability"] is None

    # Seed verified transaction, prediction, and monitoring logs
    db_session.add(
        ModelVersion(
            version_name="v3.0.0",
            algorithm="XGBoost",
            model_path="models/version_3/model.joblib",
            threshold=0.5,
            is_active=True,
        )
    )
    db_session.add(
        Transaction(
            transaction_id="TXN_MON_1",
            amount=99.0,
            transaction_time=20.0,
            features=make_pca_features(),
            actual_class=1,
        )
    )
    db_session.flush()
    db_session.add(
        Prediction(
            transaction_id="TXN_MON_1",
            predicted_class=1,
            fraud_probability=0.91,
            risk_level="Critical",
            model_version="v3.0.0",
        )
    )
    db_session.add_all(
        [
            MonitoringLog(
                event_type="DATA_DRIFT",
                severity="WARNING",
                description="Feature V1 shifted.",
                metric_value=0.31,
            ),
            MonitoringLog(
                event_type="SYSTEM_CHECK",
                severity="INFO",
                description="Routine check.",
                metric_value=0.02,
            ),
        ]
    )
    db_session.commit()

    overview = client.get("/api/v1/monitoring/overview")
    assert overview.status_code == 200
    ov_data = overview.json()["data"]
    assert ov_data["total_transactions"] == 1
    assert ov_data["verified_transactions"] == 1
    assert ov_data["predicted_fraud_count"] == 1
    assert ov_data["risk_distribution"]["Critical"] == 1
    assert ov_data["monitoring_log_counts"]["WARNING"] == 1

    logs_warn = client.get("/api/v1/monitoring/logs?severity=WARNING")
    assert logs_warn.status_code == 200
    assert logs_warn.json()["data"]["total"] == 1
    assert logs_warn.json()["data"]["items"][0]["event_type"] == "DATA_DRIFT"


def test_monitoring_drift_unavailable_then_real_psi(
    client: TestClient,
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    # 1. Missing reference CSV -> 503
    no_ref = client.get("/api/v1/monitoring/drift")
    assert no_ref.status_code == 503
    assert no_ref.json()["error_code"] == "DRIFT_REFERENCE_UNAVAILABLE"

    # 2. Reference exists, but insufficient live transactions -> 400
    rng = np.random.default_rng(11)
    ref_arr = rng.normal(0.0, 1.0, size=(200, len(CANONICAL_FEATURE_COLUMNS)))
    ref_arr[:, 0] = rng.uniform(0.0, 10000.0, size=200)
    ref_arr[:, -1] = rng.uniform(1.0, 200.0, size=200)
    ref_df = pd.DataFrame(ref_arr, columns=list(CANONICAL_FEATURE_COLUMNS))
    ref_csv = tmp_path / "reference.csv"
    ref_df.to_csv(ref_csv, index=False)

    configured = test_settings.model_copy(
        update={"DRIFT_REFERENCE_DATASET_PATH": str(ref_csv)}
    )
    client.app.dependency_overrides[get_settings] = lambda: configured  # type: ignore[union-attr]

    too_few = client.get("/api/v1/monitoring/drift")
    assert too_few.status_code == 400
    assert too_few.json()["error_code"] == "INSUFFICIENT_LIVE_DATA"

    # 3. Insert 15 live transactions with shifted V1 and Amount to trigger real drift
    for idx in range(15):
        payload = make_transaction_payload(
            transaction_id=f"TXN_DRIFT_{idx}",
            amount=5000.0 + idx * 10.0,
            transaction_time=90000.0 + idx,
            seed_offset=6.0,
        )
        assert client.post("/api/v1/transactions", json=payload).status_code == 201

    drift_resp = client.get("/api/v1/monitoring/drift")
    assert drift_resp.status_code == 200
    drift_data = drift_resp.json()["data"]
    assert drift_data["reference_sample_count"] == 200
    assert drift_data["current_sample_count"] == 15
    assert drift_data["overall_drift_detected"] is True
    assert drift_data["max_psi"] >= configured.DRIFT_PSI_THRESHOLD
    assert "Amount" in drift_data["drifted_features"]

    # Verify MonitoringLog entry was persisted
    logs = client.get("/api/v1/monitoring/logs?event_type=DATA_DRIFT")
    assert logs.status_code == 200
    assert logs.json()["data"]["total"] >= 1


def test_monitoring_model_performance_triggers_degradation_alert(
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
    # Seed 2 verified fraud transactions predicted as legitimate -> recall = 0.0 (< 0.80)
    for idx in range(2):
        txn_id = f"TXN_DEG_{idx}"
        db_session.add(
            Transaction(
                transaction_id=txn_id,
                amount=80.0,
                transaction_time=100.0,
                features=make_pca_features(),
                actual_class=1,
            )
        )
        db_session.flush()
        db_session.add(
            Prediction(
                transaction_id=txn_id,
                predicted_class=0,
                fraud_probability=0.15,
                risk_level="Low",
                model_version="v3.0.0",
            )
        )
    db_session.commit()

    assert client.post("/api/v1/metrics/evaluate", json={}).status_code == 201

    perf_resp = client.get("/api/v1/monitoring/model-performance")
    assert perf_resp.status_code == 200
    perf_data = perf_resp.json()["data"]
    assert perf_data["verified_transactions_count"] == 2
    assert perf_data["total_evaluations"] == 1
    assert perf_data["latest_snapshot"]["recall_score"] == 0.0
    assert len(perf_data["degradation_alerts"]) >= 1
