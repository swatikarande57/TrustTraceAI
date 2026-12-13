"""Dataset schema, missing-value, duplicate, and imbalance validation for TrustTraceAI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_CSV = PROJECT_ROOT / "datasets" / "raw" / "creditcard.csv"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "experiments" / "experiment_logs"

PCA_COLUMNS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))
EXPECTED_COLUMNS: tuple[str, ...] = ("Time", *PCA_COLUMNS, "Amount", "Class")


class DatasetValidationError(ValueError):
    """Raised when the dataset fails structural or label integrity checks."""


def validate_credit_card_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Validate columns, dtypes, nulls, duplicates, finiteness, and class distribution."""
    actual_cols = [str(c) for c in df.columns]
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in actual_cols]
    unexpected_cols = [col for col in actual_cols if col not in EXPECTED_COLUMNS]

    if missing_cols:
        raise DatasetValidationError(f"Dataset is missing required columns: {missing_cols}")

    row_count, col_count = df.shape
    if row_count == 0:
        raise DatasetValidationError("Dataset contains 0 rows.")

    dtypes = {col: str(df[col].dtype) for col in actual_cols}
    non_numeric_cols = [
        col for col in EXPECTED_COLUMNS if not pd.api.types.is_numeric_dtype(df[col])
    ]

    missing_per_col = {col: int(df[col].isna().sum()) for col in actual_cols}
    total_missing = int(sum(missing_per_col.values()))

    non_finite_per_col: dict[str, int] = {}
    for col in EXPECTED_COLUMNS:
        if pd.api.types.is_numeric_dtype(df[col]):
            vals = df[col].to_numpy(dtype=float)
            non_finite_per_col[col] = int(np.sum(~np.isfinite(vals)))
        else:
            non_finite_per_col[col] = -1

    duplicate_mask = df.duplicated(keep="first")
    duplicate_count = int(duplicate_mask.sum())
    duplicate_pct = round((duplicate_count / row_count) * 100.0, 6)

    dup_fraud_count = 0
    dup_legit_count = 0
    if duplicate_count > 0 and "Class" in df.columns:
        dup_classes = df.loc[duplicate_mask, "Class"]
        dup_fraud_count = int((dup_classes == 1).sum())
        dup_legit_count = int((dup_classes == 0).sum())

    class_counts_raw = df["Class"].value_counts(dropna=False).to_dict()
    class_distribution = {str(k): int(v) for k, v in class_counts_raw.items()}
    invalid_class_values = [
        val for val in df["Class"].dropna().unique().tolist() if val not in (0, 1)
    ]

    legit_count = int((df["Class"] == 0).sum())
    fraud_count = int((df["Class"] == 1).sum())
    legit_pct = round((legit_count / row_count) * 100.0, 6)
    fraud_pct = round((fraud_count / row_count) * 100.0, 6)
    imbalance_ratio = round(legit_count / fraud_count, 4) if fraud_count > 0 else None

    negative_amount_count = int((df["Amount"] < 0).sum()) if pd.api.types.is_numeric_dtype(df["Amount"]) else -1
    negative_time_count = int((df["Time"] < 0).sum()) if pd.api.types.is_numeric_dtype(df["Time"]) else -1

    issues: list[str] = []
    if unexpected_cols:
        issues.append(f"Unexpected columns present: {unexpected_cols}")
    if non_numeric_cols:
        issues.append(f"Non-numeric columns detected: {non_numeric_cols}")
    if total_missing > 0:
        cols_with_nulls = {k: v for k, v in missing_per_col.items() if v > 0}
        issues.append(f"Missing values detected: {cols_with_nulls}")
    if any(cnt > 0 for cnt in non_finite_per_col.values()):
        bad_inf = {k: v for k, v in non_finite_per_col.items() if v > 0}
        issues.append(f"Non-finite (NaN/Inf) values detected: {bad_inf}")
    if invalid_class_values:
        issues.append(f"Invalid Class labels outside {{0, 1}}: {invalid_class_values}")
    if duplicate_count > 0:
        issues.append(
            f"Detected {duplicate_count} duplicate rows ({duplicate_pct:.4f}% — "
            f"{dup_legit_count} legitimate, {dup_fraud_count} fraud); "
            "handle carefully during Phase 3 cleaning without leaking test rows."
        )
    if negative_amount_count > 0:
        issues.append(f"Detected {negative_amount_count} negative Amount values.")
    if negative_time_count > 0:
        issues.append(f"Detected {negative_time_count} negative Time values.")

    return {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "shape": {"rows": int(row_count), "columns": int(col_count)},
        "columns_verified": {
            "time_present": "Time" in actual_cols,
            "amount_present": "Amount" in actual_cols,
            "pca_v1_to_v28_present": all(col in actual_cols for col in PCA_COLUMNS),
            "class_present": "Class" in actual_cols,
            "unexpected_columns": unexpected_cols,
        },
        "data_types": dtypes,
        "missing_values": {
            "total_missing": total_missing,
            "per_column": missing_per_col,
        },
        "duplicate_rows": {
            "count": duplicate_count,
            "percentage": duplicate_pct,
            "duplicate_legitimate": dup_legit_count,
            "duplicate_fraud": dup_fraud_count,
        },
        "class_distribution": {
            "raw_counts": class_distribution,
            "legitimate_count": legit_count,
            "fraud_count": fraud_count,
            "legitimate_percentage": legit_pct,
            "fraud_percentage": fraud_pct,
            "imbalance_ratio_legit_to_fraud": imbalance_ratio,
        },
        "feature_sanity": {
            "time_min": float(df["Time"].min()),
            "time_max": float(df["Time"].max()),
            "amount_min": float(df["Amount"].min()),
            "amount_max": float(df["Amount"].max()),
            "amount_mean": round(float(df["Amount"].mean()), 4),
            "amount_median": round(float(df["Amount"].median()), 4),
            "negative_amount_count": negative_amount_count,
            "negative_time_count": negative_time_count,
        },
        "issues_detected": issues,
        "validation_passed": not bool(
            unexpected_cols or non_numeric_cols or total_missing > 0 or invalid_class_values
        ),
    }


def _format_markdown_report(report: dict[str, Any], dataset_path: Path) -> str:
    """Format validation dictionary as a readable Markdown report."""
    shape = report["shape"]
    cols = report["columns_verified"]
    missing = report["missing_values"]
    dups = report["duplicate_rows"]
    cls = report["class_distribution"]
    sanity = report["feature_sanity"]
    issues = report["issues_detected"]

    lines = [
        "# TrustTraceAI — Dataset Validation Report (Phase 2)",
        "",
        f"- **Generated At (UTC):** `{report['validated_at']}`",
        f"- **Dataset File:** `{dataset_path}`",
        f"- **Schema & Integrity Status:** `{'PASSED' if report['validation_passed'] else 'ISSUES FOUND'}`",
        "",
        "## 1. Shape & Required Columns",
        f"- **Rows:** `{shape['rows']:,}`",
        f"- **Columns:** `{shape['columns']}`",
        f"- **`Time` present:** `{cols['time_present']}`",
        f"- **`Amount` present:** `{cols['amount_present']}`",
        f"- **`V1`–`V28` present:** `{cols['pca_v1_to_v28_present']}`",
        f"- **`Class` present:** `{cols['class_present']}`",
        f"- **Unexpected columns:** `{cols['unexpected_columns']}`",
        "",
        "## 2. Class Distribution & Imbalance",
        f"- **Legitimate (`Class = 0`):** `{cls['legitimate_count']:,}` (`{cls['legitimate_percentage']:.4f}%`)",
        f"- **Fraudulent (`Class = 1`):** `{cls['fraud_count']:,}` (`{cls['fraud_percentage']:.4f}%`)",
        f"- **Imbalance Ratio (Legit : Fraud):** `{cls['imbalance_ratio_legit_to_fraud']} : 1`",
        "",
        "## 3. Data Quality Checks",
        f"- **Total Missing Values:** `{missing['total_missing']}`",
        f"- **Duplicate Rows:** `{dups['count']:,}` (`{dups['percentage']:.4f}%` — {dups['duplicate_legitimate']} legit, {dups['duplicate_fraud']} fraud)",
        f"- **Time Range:** `{sanity['time_min']}` to `{sanity['time_max']}` seconds",
        f"- **Amount Range:** `{sanity['amount_min']}` to `{sanity['amount_max']}` (mean `{sanity['amount_mean']}`, median `{sanity['amount_median']}`)",
        "",
        "## 4. Column Data Types",
        "| Column | Dtype | Missing |",
        "|---|---|---|",
    ]
    for col_name, dtype in report["data_types"].items():
        lines.append(f"| `{col_name}` | `{dtype}` | `{missing['per_column'][col_name]}` |")

    lines.extend(["", "## 5. Issues & Notes Detected"])
    if issues:
        for item in issues:
            lines.append(f"- {item}")
    else:
        lines.append("- None.")

    return "\n".join(lines) + "\n"


def run_dataset_validation(
    csv_path: Path = DEFAULT_RAW_CSV,
    report_dir: Path = DEFAULT_REPORT_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    """Load creditcard.csv, validate structure/quality, and save JSON + Markdown reports."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset CSV not found at '{csv_path}'. Acquire it via Kaggle API first."
        )

    df = pd.read_csv(csv_path)
    report = validate_credit_card_dataframe(df)
    report["dataset_path"] = str(csv_path)

    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "dataset_validation_report.json"
    md_path = report_dir / "dataset_validation_report.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_format_markdown_report(report, csv_path), encoding="utf-8")

    return report, json_path, md_path


if __name__ == "__main__":
    summary, out_json, out_md = run_dataset_validation()
    print(f"Validation saved: {out_json} and {out_md}")
    print(json.dumps({k: summary[k] for k in ("shape", "class_distribution", "duplicate_rows", "issues_detected", "validation_passed")}, indent=2))
