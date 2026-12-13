"""Deduplication, stratified train/test splitting, and train-only preprocessing pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler

from src.data_processing.validation import (
    DEFAULT_RAW_CSV,
    DEFAULT_REPORT_DIR,
    EXPECTED_COLUMNS,
    PCA_COLUMNS,
    validate_credit_card_dataframe,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
DEFAULT_PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessing_pipeline.joblib"

CANONICAL_FEATURE_COLUMNS: tuple[str, ...] = ("Time", *PCA_COLUMNS, "Amount")
TARGET_COLUMN = "Class"


def remove_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop exact duplicate rows while recording exact class-wise removal counts."""
    original_rows = int(len(df))
    dup_mask = df.duplicated(keep="first")
    removed_total = int(dup_mask.sum())
    removed_legit = int((df.loc[dup_mask, TARGET_COLUMN] == 0).sum()) if removed_total > 0 else 0
    removed_fraud = int((df.loc[dup_mask, TARGET_COLUMN] == 1).sum()) if removed_total > 0 else 0

    cleaned_df = df.loc[~dup_mask].reset_index(drop=True)
    stats = {
        "original_rows": original_rows,
        "duplicates_removed": removed_total,
        "duplicates_removed_legitimate": removed_legit,
        "duplicates_removed_fraud": removed_fraud,
        "rows_after_deduplication": int(len(cleaned_df)),
        "legitimate_after_deduplication": int((cleaned_df[TARGET_COLUMN] == 0).sum()),
        "fraud_after_deduplication": int((cleaned_df[TARGET_COLUMN] == 1).sum()),
    }
    return cleaned_df, stats


def stratified_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a reproducible stratified split preserving fraud prevalence without touching test data."""
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be strictly between 0 and 1.")

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    y = df[TARGET_COLUMN].to_numpy(dtype=int)
    train_idx, test_idx = next(splitter.split(df, y))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    return train_df, test_df


def build_base_preprocessor() -> ColumnTransformer:
    """Build a reusable scikit-learn preprocessor scaling Time and Amount with RobustScaler."""
    return ColumnTransformer(
        transformers=[
            ("scale_time", RobustScaler(), ["Time"]),
            ("pca_passthrough", "passthrough", list(PCA_COLUMNS)),
            ("scale_amount", RobustScaler(), ["Amount"]),
        ],
        remainder="drop",
    )


def _split_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute row count and class prevalence summary for a DataFrame split."""
    total = int(len(df))
    legit = int((df[TARGET_COLUMN] == 0).sum())
    fraud = int((df[TARGET_COLUMN] == 1).sum())
    return {
        "rows": total,
        "columns": int(df.shape[1]),
        "legitimate_count": legit,
        "fraud_count": fraud,
        "legitimate_percentage": round((legit / total) * 100.0, 6) if total > 0 else 0.0,
        "fraud_percentage": round((fraud / total) * 100.0, 6) if total > 0 else 0.0,
    }


def _format_preprocessing_markdown(summary: dict[str, Any]) -> str:
    """Format Phase 3 preprocessing and split summary as Markdown."""
    dedup = summary["deduplication"]
    train_stats = summary["train_split"]
    test_stats = summary["test_split"]
    lines = [
        "# TrustTraceAI — Preprocessing & Anti-Leakage Report (Phase 3)",
        "",
        f"- **Generated At (UTC):** `{summary['generated_at']}`",
        f"- **Random State:** `{summary['random_state']}`",
        f"- **Test Split Ratio:** `{summary['test_size']}`",
        "",
        "## 1. Duplicate Removal Summary",
        f"- **Original Dataset Size:** `{dedup['original_rows']:,}` rows",
        f"- **Exact Duplicates Removed:** `{dedup['duplicates_removed']:,}` "
        f"(`{dedup['duplicates_removed_legitimate']:,}` legitimate, `{dedup['duplicates_removed_fraud']}` fraud)",
        f"- **Size After Duplicate Removal:** `{dedup['rows_after_deduplication']:,}` rows "
        f"(`{dedup['legitimate_after_deduplication']:,}` legitimate, `{dedup['fraud_after_deduplication']}` fraud)",
        "",
        "## 2. Stratified Train / Test Split (Untouched Test Set)",
        "| Split | Rows | Legitimate (0) | Fraud (1) | Fraud % | Legitimate % |",
        "|---|---|---|---|---|---|",
        f"| **Train** | `{train_stats['rows']:,}` | `{train_stats['legitimate_count']:,}` | `{train_stats['fraud_count']}` | `{train_stats['fraud_percentage']:.4f}%` | `{train_stats['legitimate_percentage']:.4f}%` |",
        f"| **Test (Untouched)** | `{test_stats['rows']:,}` | `{test_stats['legitimate_count']:,}` | `{test_stats['fraud_count']}` | `{test_stats['fraud_percentage']:.4f}%` | `{test_stats['legitimate_percentage']:.4f}%` |",
        "",
        "## 3. Saved Artifacts",
        f"- **Train Split CSV:** `{summary['artifacts']['train_csv']}`",
        f"- **Test Split CSV (Untouched):** `{summary['artifacts']['test_csv']}`",
        f"- **Monitoring Reference CSV:** `{summary['artifacts']['reference_csv']}`",
        f"- **Preprocessing Pipeline Artifact (Train-Fitted Only):** `{summary['artifacts']['preprocessor_joblib']}`",
    ]
    return "\n".join(lines) + "\n"


def run_preprocessing_pipeline(
    raw_csv_path: Path = DEFAULT_RAW_CSV,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
    report_dir: Path = DEFAULT_REPORT_DIR,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute deduplication, stratified split, train-only preprocessor fitting, and artifact export."""
    if not raw_csv_path.is_file():
        raise FileNotFoundError(f"Raw dataset not found at '{raw_csv_path}'.")

    raw_df = pd.read_csv(raw_csv_path)
    validation = validate_credit_card_dataframe(raw_df)
    if not validation["validation_passed"]:
        raise ValueError(f"Dataset validation failed: {validation['issues_detected']}")

    # Order columns deterministically before deduplication and splitting
    ordered_df = raw_df[list(EXPECTED_COLUMNS)].copy()

    # 1. Remove exact duplicate rows BEFORE splitting to avoid train-test duplicate leakage
    dedup_df, dedup_stats = remove_exact_duplicates(ordered_df)

    # 2. Stratified split preserving fraud prevalence; test set stays completely untouched
    train_df, test_df = stratified_train_test_split(
        dedup_df,
        test_size=test_size,
        random_state=random_state,
    )

    # 3. Fit preprocessing ONLY on training features (never touch test_df)
    X_train = train_df[list(CANONICAL_FEATURE_COLUMNS)]
    preprocessor = build_base_preprocessor()
    preprocessor.fit(X_train)

    # Verify transformation on train and test shapes without modifying test_df on disk
    X_train_transformed = np.asarray(preprocessor.transform(X_train), dtype=float)
    X_test_transformed = np.asarray(
        preprocessor.transform(test_df[list(CANONICAL_FEATURE_COLUMNS)]),
        dtype=float,
    )
    if not (np.all(np.isfinite(X_train_transformed)) and np.all(np.isfinite(X_test_transformed))):
        raise ValueError("Preprocessed features contain non-finite values.")

    # 4. Persist processed splits, reference dataset, and train-fitted preprocessor
    processed_dir.mkdir(parents=True, exist_ok=True)
    preprocessor_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    train_csv = processed_dir / "train.csv"
    test_csv = processed_dir / "test.csv"
    reference_csv = processed_dir / "reference.csv"

    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    # Reference dataset uses raw canonical train features for drift monitoring against raw live transactions
    X_train.to_csv(reference_csv, index=False)
    joblib.dump(preprocessor, preprocessor_path)

    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "test_size": test_size,
        "random_state": random_state,
        "deduplication": dedup_stats,
        "train_split": _split_summary(train_df),
        "test_split": _split_summary(test_df),
        "transformed_feature_count": int(X_train_transformed.shape[1]),
        "artifacts": {
            "train_csv": str(train_csv),
            "test_csv": str(test_csv),
            "reference_csv": str(reference_csv),
            "preprocessor_joblib": str(preprocessor_path),
        },
    }

    json_report = report_dir / "preprocessing_report.json"
    md_report = report_dir / "preprocessing_report.md"
    json_report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_report.write_text(_format_preprocessing_markdown(summary), encoding="utf-8")
    summary["reports"] = {
        "json": str(json_report),
        "markdown": str(md_report),
    }
    return summary


if __name__ == "__main__":
    result = run_preprocessing_pipeline()
    print(json.dumps(result, indent=2))
