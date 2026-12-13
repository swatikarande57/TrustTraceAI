"""Tests for ModelLoader caching, threshold optimization, offline metrics, and V3 artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
for path_str in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from app.core.config import Settings  # noqa: E402
from app.ml.model_loader import ModelLoader, ModelUnavailableError  # noqa: E402
from app.ml.preprocessing import CANONICAL_FEATURE_COLUMNS, PCA_FEATURE_COLUMNS  # noqa: E402
from src.evaluation.metrics import compute_evaluation_metrics  # noqa: E402
from src.evaluation.threshold_optimization import (  # noqa: E402
    _select_best_threshold,
    _select_robust_threshold,
)


def _create_temp_bundle(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(77)
    X = rng.normal(0.0, 1.0, size=(60, len(CANONICAL_FEATURE_COLUMNS)))
    X[:, 0] = rng.uniform(0.0, 1000.0, size=60)
    X[:, -1] = rng.uniform(1.0, 200.0, size=60)
    y = (X[:, 1] > 0.8).astype(int)
    if y.sum() < 4:
        y[:4] = 1
        X[:4, 1] = 2.5

    df = pd.DataFrame(X, columns=list(CANONICAL_FEATURE_COLUMNS))
    pre = StandardScaler().fit(df)
    clf = LogisticRegression(random_state=42, max_iter=300).fit(pre.transform(df), y)

    model_path = tmp_path / "model.joblib"
    pre_path = tmp_path / "preprocessor.joblib"
    joblib.dump({"model": clf, "algorithm": "LogisticRegression", "threshold": 0.30}, model_path)
    joblib.dump(pre, pre_path)
    return model_path, pre_path


def test_model_loader_caches_once_and_supports_predict_and_predict_proba(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path, pre_path = _create_temp_bundle(tmp_path)
    settings = Settings(
        _env_file=None,
        MODEL_ARTIFACT_PATH=str(model_path),
        PREPROCESSOR_ARTIFACT_PATH=str(pre_path),
        DEFAULT_DECISION_THRESHOLD=0.30,
    )
    loader = ModelLoader(settings)

    load_calls = 0
    real_load = joblib.load

    def _counting_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return real_load(*args, **kwargs)

    monkeypatch.setattr(joblib, "load", _counting_load)

    features = {f"V{i}": 0.1 * i for i in range(1, 29)}
    prob_1 = loader.predict_proba(transaction_time=100.0, amount=50.0, features=features)
    cls_1, prob_2 = loader.predict(transaction_time=100.0, amount=50.0, features=features)
    cls_high, prob_3 = loader.predict(
        transaction_time=100.0, amount=50.0, features={**features, "V1": 4.0}
    )

    assert load_calls == 2  # 1 for model.joblib + 1 for preprocessor.joblib, then cached
    assert len(loader._cache) == 1
    assert 0.0 <= prob_1 <= 1.0
    assert abs(prob_1 - prob_2) < 1e-12
    assert cls_1 in (0, 1)
    assert cls_high in (0, 1)
    assert 0.0 <= prob_3 <= 1.0


def test_model_loader_missing_artifact_raises_unavailable(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        MODEL_ARTIFACT_PATH=str(tmp_path / "nonexistent.joblib"),
        PREPROCESSOR_ARTIFACT_PATH=str(tmp_path / "nonexistent_pre.joblib"),
    )
    loader = ModelLoader(settings)
    with pytest.raises(ModelUnavailableError):
        loader.load_artifacts()


def test_evaluation_metrics_and_zero_division_handling() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob_good = np.array([0.05, 0.10, 0.40, 0.80, 0.95])
    metrics = compute_evaluation_metrics(y_true=y_true, y_prob=y_prob_good, threshold=0.30)

    # At 0.30: preds=[0, 0, 1, 1, 1] -> TP=2, FP=1, TN=2, FN=0
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 1
    assert metrics["true_negatives"] == 2
    assert metrics["false_negatives"] == 0
    assert metrics["precision"] == pytest.approx(2 / 3, rel=1e-4)
    assert metrics["recall"] == pytest.approx(1.0, rel=1e-4)
    assert metrics["false_positive_rate"] == pytest.approx(1 / 3, rel=1e-4)
    assert metrics["pr_auc"] == pytest.approx(1.0, rel=1e-4)

    # Zero positive labels in ground truth must not crash or raise division by zero
    all_neg = compute_evaluation_metrics(
        y_true=np.array([0, 0, 0]),
        y_prob=np.array([0.1, 0.2, 0.4]),
        threshold=0.30,
    )
    assert all_neg["precision"] == 0.0
    assert all_neg["recall"] == 0.0
    assert all_neg["pr_auc"] == 0.0

    # All positive labels handled cleanly
    all_pos = compute_evaluation_metrics(
        y_true=np.array([1, 1]),
        y_prob=np.array([0.4, 0.9]),
        threshold=0.50,
    )
    assert all_pos["false_positive_rate"] == 0.0
    assert all_pos["pr_auc"] == 1.0


def test_threshold_selection_enforces_recall_max_f1_min_fp() -> None:
    cv_sweep = [
        {"threshold": 0.20, "recall": 0.85, "f1_score": 0.79, "false_positives": 25},
        {"threshold": 0.30, "recall": 0.82, "f1_score": 0.84, "false_positives": 14},
        {"threshold": 0.50, "recall": 0.81, "f1_score": 0.85, "false_positives": 10},
        {"threshold": 0.80, "recall": 0.78, "f1_score": 0.88, "false_positives": 4},
    ]
    test_sweep = [
        {"threshold": 0.20, "recall": 0.82, "f1_score": 0.78, "false_positives": 20},
        {"threshold": 0.30, "recall": 0.80, "f1_score": 0.82, "false_positives": 12},
        {"threshold": 0.50, "recall": 0.76, "f1_score": 0.83, "false_positives": 7},
        {"threshold": 0.80, "recall": 0.74, "f1_score": 0.85, "false_positives": 3},
    ]

    cv_best, met = _select_best_threshold(cv_sweep, min_recall=0.80)
    assert met is True
    assert cv_best["threshold"] == 0.50

    sel_cv, sel_test, both_met = _select_robust_threshold(cv_sweep, test_sweep, min_recall=0.80)
    assert both_met is True
    assert sel_cv["threshold"] == 0.30
    assert sel_test["threshold"] == 0.30


def test_production_v3_artifacts_end_to_end_when_present() -> None:
    model_file = PROJECT_ROOT / "models" / "version_3" / "model.joblib"
    preproc_file = PROJECT_ROOT / "models" / "version_3" / "preprocessor.joblib"
    meta_file = PROJECT_ROOT / "models" / "version_3" / "metadata.json"

    if not (model_file.is_file() and preproc_file.is_file() and meta_file.is_file()):
        pytest.skip("Trained v3 production artifacts not present in workspace.")

    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    assert metadata["version_name"] == "v3.0-production"
    assert metadata["decision_threshold"] == pytest.approx(0.30)

    settings = Settings(
        _env_file=None,
        MODEL_ARTIFACT_PATH=str(model_file),
        PREPROCESSOR_ARTIFACT_PATH=str(preproc_file),
        DEFAULT_DECISION_THRESHOLD=0.30,
    )
    loader = ModelLoader(settings)
    artifact = loader.load_artifacts()

    assert artifact.algorithm == "XGBoost"
    assert artifact.default_threshold == pytest.approx(0.30)

    zero_features = {col: 0.0 for col in PCA_FEATURE_COLUMNS}
    pred_cls, prob = loader.predict(transaction_time=100.0, amount=25.0, features=zero_features)
    assert pred_cls in (0, 1)
    assert 0.0 <= prob <= 1.0
