"""Version 1: Baseline Logistic Regression trainer evaluated on untouched test split."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data_processing.preprocessing import (
    CANONICAL_FEATURE_COLUMNS,
    DEFAULT_PREPROCESSOR_PATH,
    DEFAULT_PROCESSED_DIR,
    TARGET_COLUMN,
)
from src.evaluation.metrics import compute_evaluation_metrics, utc_now_iso, write_version_report
from src.model_selection.registry import register_model_version

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V1_MODEL_DIR = PROJECT_ROOT / "models" / "version_1"
V1_MODEL_PATH = V1_MODEL_DIR / "logistic_regression.joblib"
V1_METADATA_PATH = V1_MODEL_DIR / "metadata.json"
COMPARISON_DIR = PROJECT_ROOT / "experiments" / "model_comparison"
V1_REPORT_JSON = COMPARISON_DIR / "v1_report.json"
V1_REPORT_MD = COMPARISON_DIR / "v1_report.md"

V1_VERSION_NAME = "v1.0-logistic"
V1_RELATIVE_MODEL_PATH = "models/version_1/logistic_regression.joblib"


def train_and_evaluate_v1(
    train_csv_path: Path = DEFAULT_PROCESSED_DIR / "train.csv",
    test_csv_path: Path = DEFAULT_PROCESSED_DIR / "test.csv",
    preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
    model_output_path: Path = V1_MODEL_PATH,
    metadata_output_path: Path = V1_METADATA_PATH,
    register_in_db: bool = True,
    set_active_in_db: bool = True,
    decision_threshold: float = 0.50,
) -> dict[str, Any]:
    """Train baseline Logistic Regression on train.csv and evaluate on untouched test.csv."""
    for required_file in (train_csv_path, test_csv_path, preprocessor_path):
        if not required_file.is_file():
            raise FileNotFoundError(f"Required input artifact not found: '{required_file}'")

    train_df = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)
    preprocessor = joblib.load(preprocessor_path)

    X_train_raw = train_df[list(CANONICAL_FEATURE_COLUMNS)]
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)

    X_test_raw = test_df[list(CANONICAL_FEATURE_COLUMNS)]
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)

    # Transform using the train-only fitted preprocessing pipeline (zero test leakage)
    X_train_prepared = np.asarray(preprocessor.transform(X_train_raw), dtype=float)
    X_test_prepared = np.asarray(preprocessor.transform(X_test_raw), dtype=float)

    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
    )

    t0 = time.perf_counter()
    clf.fit(X_train_prepared, y_train)
    training_duration = round(time.perf_counter() - t0, 4)

    # Evaluate strictly on untouched imbalanced test set using predicted probabilities
    y_test_prob = clf.predict_proba(X_test_prepared)[:, 1]
    eval_metrics = compute_evaluation_metrics(
        y_true=y_test,
        y_prob=y_test_prob,
        threshold=decision_threshold,
    )

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)

    artifact_bundle = {
        "model": clf,
        "preprocessor": preprocessor,
        "algorithm": "LogisticRegression",
        "version": V1_VERSION_NAME,
        "threshold": decision_threshold,
        "feature_columns": list(CANONICAL_FEATURE_COLUMNS),
    }
    joblib.dump(artifact_bundle, model_output_path)

    model_params = {k: v for k, v in clf.get_params().items()}
    model_params["n_iter_actual"] = [int(x) for x in getattr(clf, "n_iter_", [])]

    report: dict[str, Any] = {
        "evaluated_at": utc_now_iso(),
        "version_name": V1_VERSION_NAME,
        "algorithm": "LogisticRegression",
        "imbalance_strategy": "class_weight='balanced' (train only, no SMOTE)",
        "training_samples": int(len(y_train)),
        "training_fraud_count": int(np.sum(y_train == 1)),
        "training_duration_seconds": training_duration,
        "model_parameters": model_params,
        "evaluation_metrics": eval_metrics,
        "artifacts": {
            "model_joblib": str(model_output_path),
            "preprocessor_joblib": str(preprocessor_path),
            "metadata_json": str(metadata_output_path),
        },
    }

    if register_in_db:
        db_record = register_model_version(
            version_name=V1_VERSION_NAME,
            algorithm="LogisticRegression",
            model_path=V1_RELATIVE_MODEL_PATH,
            threshold=decision_threshold,
            is_active=set_active_in_db,
        )
        report["database_registration"] = db_record

    metadata_output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_version_report(
        report=report,
        json_path=V1_REPORT_JSON,
        md_path=V1_REPORT_MD,
        title="TrustTraceAI — Version 1 Baseline Logistic Regression Report",
    )
    return report


if __name__ == "__main__":
    out = train_and_evaluate_v1()
    print(json.dumps(out, indent=2))
