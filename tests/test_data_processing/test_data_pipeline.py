"""Tests for dataset validation, deduplication, stratified splitting, and feature pipelines."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
for path_str in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from app.ml.preprocessing import PCA_FEATURE_COLUMNS, prepare_feature_frame  # noqa: E402
from src.data_processing.preprocessing import (  # noqa: E402
    CANONICAL_FEATURE_COLUMNS,
    build_base_preprocessor,
    remove_exact_duplicates,
    stratified_train_test_split,
)
from src.data_processing.validation import (  # noqa: E402
    DatasetValidationError,
    validate_credit_card_dataframe,
)
from src.feature_engineering.transformers import (  # noqa: E402
    FraudFeatureEngineer,
    build_v2_preprocessor,
)


def _make_synthetic_credit_df(n_legit: int = 190, n_fraud: int = 10) -> pd.DataFrame:
    """Create a realistic synthetic ULB-schema DataFrame for fast unit tests."""
    rng = np.random.default_rng(123)
    total = n_legit + n_fraud
    data: dict[str, np.ndarray] = {
        "Time": np.linspace(0.0, 170000.0, total),
    }
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0.0, 1.0, size=total)
    data["Amount"] = rng.uniform(1.0, 300.0, size=total)
    labels = np.array([0] * n_legit + [1] * n_fraud, dtype=int)
    data["Class"] = labels
    return pd.DataFrame(data)


def test_validate_credit_card_dataframe_reports_duplicates_and_rejects_bad_schema() -> None:
    df = _make_synthetic_credit_df(95, 5)
    df_with_dups = pd.concat([df, df.iloc[[0, 1, 99]]], ignore_index=True)

    report = validate_credit_card_dataframe(df_with_dups)
    assert report["validation_passed"] is True
    assert report["shape"] == {"rows": 103, "columns": 31}
    assert report["columns_verified"]["time_present"] is True
    assert report["columns_verified"]["amount_present"] is True
    assert report["columns_verified"]["pca_v1_to_v28_present"] is True
    assert report["columns_verified"]["class_present"] is True
    assert report["missing_values"]["total_missing"] == 0
    assert report["duplicate_rows"]["count"] == 3
    assert report["duplicate_rows"]["duplicate_legitimate"] == 2
    assert report["duplicate_rows"]["duplicate_fraud"] == 1
    assert report["class_distribution"]["fraud_count"] == 6

    with pytest.raises(DatasetValidationError):
        validate_credit_card_dataframe(df.drop(columns=["V14"]))


def test_remove_duplicates_and_stratified_split_prevent_leakage() -> None:
    df = _make_synthetic_credit_df(190, 10)
    df_with_dups = pd.concat([df, df.iloc[:4]], ignore_index=True)

    dedup_df, stats = remove_exact_duplicates(df_with_dups)
    assert stats["original_rows"] == 204
    assert stats["duplicates_removed"] == 4
    assert stats["rows_after_deduplication"] == 200

    train_df, test_df = stratified_train_test_split(dedup_df, test_size=0.20, random_state=42)
    assert len(train_df) == 160
    assert len(test_df) == 40
    assert int(train_df["Class"].sum()) == 8
    assert int(test_df["Class"].sum()) == 2
    assert int(train_df.duplicated().sum()) == 0
    assert int(test_df.duplicated().sum()) == 0
    assert len(pd.merge(train_df, test_df, how="inner")) == 0


def test_base_preprocessor_fits_exclusively_on_train_data() -> None:
    df = _make_synthetic_credit_df(160, 10)
    train_df, test_df = stratified_train_test_split(df, test_size=0.20, random_state=42)

    # Inject extreme outliers into test set ONLY; scaler parameters must stay unaffected
    test_perturbed = test_df.copy()
    test_perturbed["Amount"] = 1_000_000.0
    test_perturbed["Time"] = 9_999_999.0

    X_train = train_df[list(CANONICAL_FEATURE_COLUMNS)]
    pre = build_base_preprocessor()
    pre.fit(X_train)

    assert np.isclose(pre.named_transformers_["scale_time"].center_[0], X_train["Time"].median())
    assert np.isclose(
        pre.named_transformers_["scale_amount"].center_[0], X_train["Amount"].median()
    )

    transformed_test = pre.transform(test_perturbed[list(CANONICAL_FEATURE_COLUMNS)])
    assert transformed_test.shape == (len(test_perturbed), 30)
    assert np.all(np.isfinite(transformed_test))


def test_feature_engineering_transformer_and_backend_alignment() -> None:
    df = _make_synthetic_credit_df(80, 5)
    X_train = df[list(CANONICAL_FEATURE_COLUMNS)]

    base_pre = build_base_preprocessor().fit(X_train)
    v2_pre = build_v2_preprocessor(
        base_preprocessor=base_pre,
        selected_features=("pca_l2_norm", "V12_sq", "V17_x_V12", "time_hour_sin"),
        top_pca_cols=("V17", "V14", "V12"),
    )
    X_v2 = v2_pre.fit_transform(X_train)
    assert X_v2.shape == (85, 34)
    assert np.all(np.isfinite(X_v2))

    # Verify stateless single-row transformation via backend prepare_feature_frame
    row = X_train.iloc[0]
    feats = {c: float(row[c]) for c in PCA_FEATURE_COLUMNS}
    single = prepare_feature_frame(float(row["Time"]), float(row["Amount"]), feats, preprocessor=v2_pre)
    assert single.shape == (1, 34)

    fe = FraudFeatureEngineer(selected_features=("pca_l2_norm",), top_pca_cols=("V17", "V14", "V12"))
    fe.fit(X_train)
    assert fe.transform(X_train.iloc[:3]).shape == (3, 1)
