"""Version 2: Feature-engineered Logistic Regression trainer and V1 vs V2 comparator."""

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
from src.data_processing.validation import PCA_COLUMNS
from src.evaluation.metrics import compute_evaluation_metrics, utc_now_iso
from src.feature_engineering.transformers import (
    build_v2_preprocessor,
    select_valuable_features_cv,
)
from src.model_selection.registry import register_model_version

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V1_REPORT_JSON = PROJECT_ROOT / "experiments" / "model_comparison" / "v1_report.json"
V2_MODEL_DIR = PROJECT_ROOT / "models" / "version_2"
V2_MODEL_PATH = V2_MODEL_DIR / "logistic_regression_feature_engineered.joblib"
V2_METADATA_PATH = V2_MODEL_DIR / "metadata.json"
COMPARISON_DIR = PROJECT_ROOT / "experiments" / "model_comparison"
V1_VS_V2_JSON = COMPARISON_DIR / "v1_vs_v2.json"
V1_VS_V2_MD = COMPARISON_DIR / "v1_vs_v2.md"

V2_VERSION_NAME = "v2.0-feature-engineered"
V2_RELATIVE_MODEL_PATH = "models/version_2/logistic_regression_feature_engineered.joblib"


def _base_feature_names_from_preprocessor() -> list[str]:
    """Match exact column order emitted by models/preprocessing_pipeline.joblib."""
    return ["Time", *PCA_COLUMNS, "Amount"]


def _build_feature_importance_table(
    clf: LogisticRegression,
    feature_names: list[str],
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Rank Logistic Regression feature coefficients by absolute magnitude."""
    coefs = np.asarray(clf.coef_[0], dtype=float)
    ranked = sorted(
        zip(feature_names, coefs, strict=True),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    return [
        {
            "rank": idx + 1,
            "feature": name,
            "coefficient": round(float(val), 6),
            "abs_importance": round(float(abs(val)), 6),
        }
        for idx, (name, val) in enumerate(ranked[:top_n])
    ]


def _format_v1_vs_v2_markdown(report: dict[str, Any]) -> str:
    """Format Version 1 vs Version 2 comparison report as Markdown."""
    v1_m = report["version_1_metrics"]
    v2_m = report["version_2_metrics"]
    deltas = report["metric_improvements"]
    fe = report["feature_engineering"]
    corr = fe["correlation_analysis"]

    lines = [
        "# TrustTraceAI — Version 1 vs Version 2 Comparison Report",
        "",
        f"- **Generated At (UTC):** `{report['evaluated_at']}`",
        f"- **Version 1:** `{report['version_1_name']}` (30 base features)",
        f"- **Version 2:** `{report['version_2_name']}` ({len(report['feature_list'])} features)",
        f"- **Untouched Test Set:** `{v2_m['sample_count']:,}` samples "
        f"(`{v2_m['actual_positive_count']}` fraud, `{v2_m['actual_negative_count']:,}` legitimate)",
        f"- **V2 Training Duration (s):** `{report['training_duration_seconds']:.4f}`",
        "",
        "## 1. Version 1 vs Version 2 Test Metrics Comparison",
        "| Metric | Version 1 (`v1.0-logistic`) | Version 2 (`v2.0-feature-engineered`) | Delta (V2 - V1) |",
        "|---|---|---|---|",
        f"| **PR-AUC** | `{v1_m['pr_auc']:.6f}` | `{v2_m['pr_auc']:.6f}` | `{deltas['pr_auc']:+.6f}` |",
        f"| **Precision** | `{v1_m['precision']:.6f}` | `{v2_m['precision']:.6f}` | `{deltas['precision']:+.6f}` |",
        f"| **Recall** | `{v1_m['recall']:.6f}` | `{v2_m['recall']:.6f}` | `{deltas['recall']:+.6f}` |",
        f"| **F1-Score** | `{v1_m['f1_score']:.6f}` | `{v2_m['f1_score']:.6f}` | `{deltas['f1_score']:+.6f}` |",
        f"| **False Positive Rate (FPR)** | `{v1_m['false_positive_rate']:.6f}` | `{v2_m['false_positive_rate']:.6f}` | `{deltas['false_positive_rate']:+.6f}` |",
        f"| **False Positives (FP)** | `{v1_m['false_positives']:,}` | `{v2_m['false_positives']:,}` | `{deltas['false_positives']:+,}` |",
        f"| **False Negatives (FN)** | `{v1_m['false_negatives']:,}` | `{v2_m['false_negatives']:,}` | `{deltas['false_negatives']:+,}` |",
        "",
        "## 2. Confusion Matrix Comparison",
        "### Version 1 (`v1.0-logistic`)",
        f"- TN=`{v1_m['true_negatives']:,}`, FP=`{v1_m['false_positives']:,}`, FN=`{v1_m['false_negatives']:,}`, TP=`{v1_m['true_positives']:,}`",
        "",
        "### Version 2 (`v2.0-feature-engineered`)",
        f"- TN=`{v2_m['true_negatives']:,}`, FP=`{v2_m['false_positives']:,}`, FN=`{v2_m['false_negatives']:,}`, TP=`{v2_m['true_positives']:,}`",
        "",
        "## 3. Feature Selection & Engineering (Train-Only 5-Fold Stratified CV)",
        f"- **Baseline CV PR-AUC:** `{fe['baseline_cv_metrics']['pr_auc']:.6f}`",
        f"- **Selected Features CV PR-AUC:** `{fe['selected_cv_metrics']['pr_auc']:.6f}`",
        f"- **Kept Engineered Features ({len(fe['selected_features'])}):** `{fe['selected_features']}`",
        "",
        "### Removed / Rejected Candidate Features",
    ]
    for rej in fe["rejected_features"]:
        lines.append(f"- `{rej['feature']}` — {rej['reason']}")

    lines.extend([
        "",
        "## 4. Train-Set Correlation Analysis (Top Candidate Correlations with Class)",
        "| Feature | Pearson Correlation with Class |",
        "|---|---|",
    ])
    for feat, corr_val in corr["candidate_feature_target_correlations"].items():
        lines.append(f"| `{feat}` | `{corr_val:+.6f}` |")

    lines.extend([
        "",
        "## 5. Top 15 Features by Logistic Regression Coefficient Magnitude",
        "| Rank | Feature | Coefficient | Abs Importance |",
        "|---|---|---|---|",
    ])
    for row in report["feature_importance_top_15"]:
        lines.append(
            f"| {row['rank']} | `{row['feature']}` | `{row['coefficient']:+.6f}` | `{row['abs_importance']:.6f}` |"
        )

    lines.extend([
        "",
        "## 6. Saved Artifacts",
        f"- **Model Bundle:** `{report['artifacts']['model_joblib']}`",
        f"- **Metadata JSON:** `{report['artifacts']['metadata_json']}`",
    ])
    return "\n".join(lines) + "\n"


def train_and_evaluate_v2(
    train_csv_path: Path = DEFAULT_PROCESSED_DIR / "train.csv",
    test_csv_path: Path = DEFAULT_PROCESSED_DIR / "test.csv",
    base_preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
    v1_report_path: Path = V1_REPORT_JSON,
    model_output_path: Path = V2_MODEL_PATH,
    metadata_output_path: Path = V2_METADATA_PATH,
    register_in_db: bool = True,
    decision_threshold: float = 0.50,
) -> dict[str, Any]:
    """Select beneficial features via CV on train.csv, retrain LogisticRegression, and compare vs V1."""
    for req in (train_csv_path, test_csv_path, base_preprocessor_path, v1_report_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required input artifact not found: '{req}'")

    train_df = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)
    base_preprocessor = joblib.load(base_preprocessor_path)
    v1_report = json.loads(v1_report_path.read_text(encoding="utf-8"))

    # 1. Train-only CV feature selection (strictly keeps features that improve validation metrics)
    fe_selection = select_valuable_features_cv(train_df, n_splits=5, random_state=42)
    selected_features = tuple(fe_selection["selected_features"])
    top_pca_cols = tuple(fe_selection["correlation_analysis"]["top_pca_axes_for_candidates"])

    X_train_raw = train_df[list(CANONICAL_FEATURE_COLUMNS)]
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
    X_test_raw = test_df[list(CANONICAL_FEATURE_COLUMNS)]
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)

    # 2. Compose V2 preprocessor (reusing base_preprocessor + scaled selected engineered features)
    v2_preprocessor = build_v2_preprocessor(
        base_preprocessor=base_preprocessor,
        selected_features=selected_features,
        top_pca_cols=top_pca_cols,
    )
    X_train_v2 = np.asarray(v2_preprocessor.fit_transform(X_train_raw), dtype=float)
    X_test_v2 = np.asarray(v2_preprocessor.transform(X_test_raw), dtype=float)

    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
    )
    t0 = time.perf_counter()
    clf.fit(X_train_v2, y_train)
    training_duration = round(time.perf_counter() - t0, 4)

    y_test_prob = clf.predict_proba(X_test_v2)[:, 1]
    v2_metrics = compute_evaluation_metrics(
        y_true=y_test,
        y_prob=y_test_prob,
        threshold=decision_threshold,
    )

    feature_list = [*_base_feature_names_from_preprocessor(), *selected_features]
    importance_top = _build_feature_importance_table(clf, feature_list, top_n=15)

    v1_metrics = v1_report["evaluation_metrics"]
    deltas = {
        "pr_auc": round(float(v2_metrics["pr_auc"] - v1_metrics["pr_auc"]), 6),
        "precision": round(float(v2_metrics["precision"] - v1_metrics["precision"]), 6),
        "recall": round(float(v2_metrics["recall"] - v1_metrics["recall"]), 6),
        "f1_score": round(float(v2_metrics["f1_score"] - v1_metrics["f1_score"]), 6),
        "false_positive_rate": round(
            float(v2_metrics["false_positive_rate"] - v1_metrics["false_positive_rate"]),
            6,
        ),
        "false_positives": int(v2_metrics["false_positives"] - v1_metrics["false_positives"]),
        "false_negatives": int(v2_metrics["false_negatives"] - v1_metrics["false_negatives"]),
    }

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    artifact_bundle = {
        "model": clf,
        "preprocessor": v2_preprocessor,
        "algorithm": "LogisticRegression",
        "version": V2_VERSION_NAME,
        "threshold": decision_threshold,
        "feature_columns": list(CANONICAL_FEATURE_COLUMNS),
        "engineered_features": list(selected_features),
        "full_feature_names": feature_list,
    }
    joblib.dump(artifact_bundle, model_output_path)

    model_params = {k: v for k, v in clf.get_params().items()}
    model_params["n_iter_actual"] = [int(x) for x in getattr(clf, "n_iter_", [])]

    report: dict[str, Any] = {
        "evaluated_at": utc_now_iso(),
        "version_1_name": v1_report["version_name"],
        "version_2_name": V2_VERSION_NAME,
        "algorithm": "LogisticRegression",
        "imbalance_strategy": "class_weight='balanced' (train only, no SMOTE)",
        "training_samples": int(len(y_train)),
        "training_duration_seconds": training_duration,
        "model_parameters": model_params,
        "feature_list": feature_list,
        "feature_engineering": fe_selection,
        "feature_importance_top_15": importance_top,
        "version_1_metrics": v1_metrics,
        "version_2_metrics": v2_metrics,
        "metric_improvements": deltas,
        "artifacts": {
            "model_joblib": str(model_output_path),
            "base_preprocessor_joblib": str(base_preprocessor_path),
            "metadata_json": str(metadata_output_path),
        },
    }

    if register_in_db:
        # Promote V2 in registry only if primary selection metric (PR-AUC) improves over V1
        is_better_pr_auc = v2_metrics["pr_auc"] >= v1_metrics["pr_auc"]
        report["database_registration"] = register_model_version(
            version_name=V2_VERSION_NAME,
            algorithm="LogisticRegression (FeatureEngineered)",
            model_path=V2_RELATIVE_MODEL_PATH,
            threshold=decision_threshold,
            is_active=is_better_pr_auc,
        )

    metadata_output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    V1_VS_V2_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    V1_VS_V2_MD.write_text(_format_v1_vs_v2_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = train_and_evaluate_v2()
    print(json.dumps(
        {
            "version_2_name": result["version_2_name"],
            "selected_features": result["feature_engineering"]["selected_features"],
            "training_duration_seconds": result["training_duration_seconds"],
            "version_1_metrics": result["version_1_metrics"],
            "version_2_metrics": result["version_2_metrics"],
            "metric_improvements": result["metric_improvements"],
            "database_registration": result.get("database_registration"),
        },
        indent=2,
    ))
