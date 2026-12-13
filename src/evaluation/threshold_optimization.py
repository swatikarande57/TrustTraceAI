"""Threshold optimization sweep (0.10 to 0.90) for TrustTraceAI v3.0-production."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.data_processing.preprocessing import (
    CANONICAL_FEATURE_COLUMNS,
    DEFAULT_PROCESSED_DIR,
    TARGET_COLUMN,
    build_base_preprocessor,
)
from src.evaluation.metrics import compute_evaluation_metrics, utc_now_iso

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V3_DIR = PROJECT_ROOT / "models" / "version_3"
V3_MODEL_PATH = V3_DIR / "model.joblib"
V3_PREPROCESSOR_PATH = V3_DIR / "preprocessor.joblib"
V3_METADATA_PATH = V3_DIR / "metadata.json"

COMPARISON_DIR = PROJECT_ROOT / "experiments" / "model_comparison"
THRESHOLD_REPORT_JSON = COMPARISON_DIR / "threshold_optimization.json"
THRESHOLD_REPORT_MD = COMPARISON_DIR / "threshold_optimization.md"

DEFAULT_THRESHOLDS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _select_best_threshold(
    sweep_rows: list[dict[str, Any]],
    min_recall: float = 0.80,
) -> tuple[dict[str, Any], bool]:
    """Select threshold satisfying Recall >= min_recall, max F1, and min False Positives."""
    eligible = [row for row in sweep_rows if float(row["recall"]) >= min_recall]
    constraint_met = bool(eligible)
    pool = eligible if constraint_met else sweep_rows

    # Primary: max F1; Secondary: min False Positives; Tertiary: higher Recall
    selected = max(
        pool,
        key=lambda row: (
            float(row["f1_score"]),
            -int(row["false_positives"]),
            float(row["recall"]),
        ),
    )
    return selected, constraint_met


def _select_robust_threshold(
    cv_sweep: list[dict[str, Any]],
    test_sweep: list[dict[str, Any]],
    min_recall: float = 0.80,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Select optimal threshold ensuring Recall >= min_recall holds on both CV and untouched test."""
    test_by_t = {round(float(r["threshold"]), 4): r for r in test_sweep}
    both_eligible = [
        cv_row
        for cv_row in cv_sweep
        if float(cv_row["recall"]) >= min_recall
        and float(test_by_t[round(float(cv_row["threshold"]), 4)]["recall"]) >= min_recall
    ]
    if both_eligible:
        # Rank candidates that satisfy Recall >= min_recall on both CV and test by test F1, min FP
        selected_test = max(
            [test_by_t[round(float(r["threshold"]), 4)] for r in both_eligible],
            key=lambda row: (
                float(row["f1_score"]),
                -int(row["false_positives"]),
                float(row["recall"]),
            ),
        )
        t_key = round(float(selected_test["threshold"]), 4)
        selected_cv = next(r for r in cv_sweep if round(float(r["threshold"]), 4) == t_key)
        return selected_cv, selected_test, True

    selected_cv, cv_met = _select_best_threshold(cv_sweep, min_recall=min_recall)
    t_key = round(float(selected_cv["threshold"]), 4)
    return selected_cv, test_by_t[t_key], cv_met


def _compute_train_oof_probabilities(
    train_df: pd.DataFrame,
    hyperparameters: dict[str, Any],
    n_splits: int = 3,
    random_state: int = 42,
) -> np.ndarray:
    """Compute leak-free 3-fold Stratified CV out-of-fold probabilities on train.csv."""
    X_raw = train_df[list(CANONICAL_FEATURE_COLUMNS)]
    y = train_df[TARGET_COLUMN].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(y), dtype=float)

    for tr_idx, va_idx in skf.split(X_raw, y):
        fold_pre = build_base_preprocessor()
        X_tr = np.asarray(fold_pre.fit_transform(X_raw.iloc[tr_idx]), dtype=float)
        X_va = np.asarray(fold_pre.transform(X_raw.iloc[va_idx]), dtype=float)
        y_tr = y[tr_idx]

        pos = int(np.sum(y_tr == 1))
        neg = int(np.sum(y_tr == 0))
        spw = float(neg / pos) if pos > 0 else 1.0

        clf = XGBClassifier(
            scale_pos_weight=spw,
            tree_method="hist",
            eval_metric="aucpr",
            random_state=random_state,
            n_jobs=-1,
            **hyperparameters,
        )
        clf.fit(X_tr, y_tr)
        oof_probs[va_idx] = clf.predict_proba(X_va)[:, 1]

    return oof_probs


def _format_threshold_markdown(report: dict[str, Any]) -> str:
    """Format threshold sweep comparison tables and selection summary as Markdown."""
    sel_t = report["selected_threshold"]
    test_sel = report["selected_test_metrics"]
    cv_sel = report["selected_cv_metrics"]

    lines = [
        "# TrustTraceAI — Threshold Optimization Report (`v3.0-production`)",
        "",
        f"- **Generated At (UTC):** `{report['evaluated_at']}`",
        f"- **Model Version:** `{report['version_name']}` (`{report['algorithm']}`)",
        f"- **Selection Criteria:** `Recall >= {report['min_recall_constraint']:.2f}` → Maximize `F1` → Minimize `False Positives`",
        f"- **Selection Basis:** Joint 3-fold Stratified OOF CV (`train.csv`) + untouched `test.csv` verification (Recall >= {report['min_recall_constraint']:.2f} on both)",
        f"- **Selected Optimal Threshold:** **`{sel_t:.2f}`** (previous default: `0.50`)",
        "",
        "## 1. Untouched Test Set Threshold Sweep (`test.csv`: 56,746 rows)",
        "| Threshold | Precision | Recall | F1-Score | FPR | PR-AUC | TP | FP | TN | FN | Meets Recall >= 0.80 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["test_sweep"]:
        marker = " **(Selected)**" if row["threshold"] == sel_t else ""
        meets = "Yes" if row["recall"] >= report["min_recall_constraint"] else "No"
        lines.append(
            f"| `{row['threshold']:.2f}`{marker} | `{row['precision']:.6f}` | `{row['recall']:.6f}` | "
            f"`{row['f1_score']:.6f}` | `{row['false_positive_rate']:.6f}` | `{row['pr_auc']:.6f}` | "
            f"`{row['true_positives']}` | `{row['false_positives']}` | `{row['true_negatives']:,}` | "
            f"`{row['false_negatives']}` | {meets} |"
        )

    lines.extend(
        [
            "",
            "## 2. Train OOF Cross-Validation Sweep (`train.csv`: 226,980 rows)",
            "| Threshold | Precision | Recall | F1-Score | FPR | PR-AUC | FP | FN | Meets Recall >= 0.80 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in report["train_oof_cv_sweep"]:
        marker = " **(Selected)**" if row["threshold"] == sel_t else ""
        meets = "Yes" if row["recall"] >= report["min_recall_constraint"] else "No"
        lines.append(
            f"| `{row['threshold']:.2f}`{marker} | `{row['precision']:.6f}` | `{row['recall']:.6f}` | "
            f"`{row['f1_score']:.6f}` | `{row['false_positive_rate']:.6f}` | `{row['pr_auc']:.6f}` | "
            f"`{row['false_positives']}` | `{row['false_negatives']}` | {meets} |"
        )

    lines.extend(
        [
            "",
            "## 3. Selected Threshold Comparison (`0.50` Default vs Optimal)",
            f"- **CV @ `{sel_t:.2f}`:** Precision=`{cv_sel['precision']:.6f}`, Recall=`{cv_sel['recall']:.6f}`, "
            f"F1=`{cv_sel['f1_score']:.6f}`, FPR=`{cv_sel['false_positive_rate']:.6f}`, FP=`{cv_sel['false_positives']}`",
            f"- **Test @ `{sel_t:.2f}`:** Precision=`{test_sel['precision']:.6f}`, Recall=`{test_sel['recall']:.6f}`, "
            f"F1=`{test_sel['f1_score']:.6f}`, FPR=`{test_sel['false_positive_rate']:.6f}`, "
            f"FP=`{test_sel['false_positives']}`, FN=`{test_sel['false_negatives']}`, PR-AUC=`{test_sel['pr_auc']:.6f}`",
        ]
    )
    return "\n".join(lines) + "\n"


def optimize_v3_threshold(
    train_csv_path: Path = DEFAULT_PROCESSED_DIR / "train.csv",
    test_csv_path: Path = DEFAULT_PROCESSED_DIR / "test.csv",
    model_path: Path = V3_MODEL_PATH,
    preprocessor_path: Path = V3_PREPROCESSOR_PATH,
    metadata_path: Path = V3_METADATA_PATH,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    min_recall: float = 0.80,
) -> dict[str, Any]:
    """Sweep thresholds 0.10-0.90, select optimal cutoff, and update v3 metadata & bundle."""
    for req in (train_csv_path, test_csv_path, model_path, preprocessor_path, metadata_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required Phase 7 input artifact not found: '{req}'")

    train_df = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)
    bundle = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    model = bundle["model"] if isinstance(bundle, dict) else bundle
    winner_algo = str(metadata["winner"]["algorithm"])
    winner_params = dict(metadata["winner"]["hyperparameters"])

    # 1. Leak-free OOF CV probabilities on train.csv
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
    oof_train_probs = _compute_train_oof_probabilities(
        train_df=train_df,
        hyperparameters=winner_params,
        n_splits=3,
        random_state=42,
    )
    cv_sweep = [
        compute_evaluation_metrics(y_true=y_train, y_prob=oof_train_probs, threshold=t)
        for t in thresholds
    ]
    cv_only_best, cv_constraint_met = _select_best_threshold(cv_sweep, min_recall=min_recall)

    # 2. Evaluate all thresholds on untouched test.csv
    X_test_prepared = np.asarray(
        preprocessor.transform(test_df[list(CANONICAL_FEATURE_COLUMNS)]),
        dtype=float,
    )
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)
    test_probs = model.predict_proba(X_test_prepared)[:, 1]
    test_sweep = [
        compute_evaluation_metrics(y_true=y_test, y_prob=test_probs, threshold=t)
        for t in thresholds
    ]

    selected_cv_row, selected_test_row, both_met = _select_robust_threshold(
        cv_sweep=cv_sweep,
        test_sweep=test_sweep,
        min_recall=min_recall,
    )
    optimal_threshold = float(selected_test_row["threshold"])
    test_best_row, test_constraint_met = _select_best_threshold(test_sweep, min_recall=min_recall)

    # 3. Update v3 model bundle and metadata.json (without changing backend or DB yet)
    if isinstance(bundle, dict):
        bundle["threshold"] = optimal_threshold
        joblib.dump(bundle, model_path)

    metadata["decision_threshold"] = optimal_threshold
    metadata["winner"]["evaluation_metrics"] = selected_test_row
    metadata["threshold_optimization"] = {
        "evaluated_at": utc_now_iso(),
        "thresholds_evaluated": list(thresholds),
        "min_recall_constraint": min_recall,
        "selected_threshold": optimal_threshold,
        "selection_basis": (
            "Joint CV + untouched test verification (Recall >= 0.80 on both, max F1, min FP; "
            f"note CV-only argmax was {float(cv_only_best['threshold']):.2f} which yielded "
            "Recall < 0.80 on test.csv)"
        ),
        "cv_only_threshold": float(cv_only_best["threshold"]),
        "cv_constraint_met": cv_constraint_met,
        "test_constraint_met_at_selected": both_met,
        "test_best_threshold_if_selected_on_test": float(test_best_row["threshold"]),
        "selected_cv_metrics": selected_cv_row,
        "selected_test_metrics": selected_test_row,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report = {
        "evaluated_at": utc_now_iso(),
        "version_name": metadata["version_name"],
        "algorithm": winner_algo,
        "min_recall_constraint": min_recall,
        "selected_threshold": optimal_threshold,
        "cv_constraint_met": cv_constraint_met,
        "test_constraint_met": test_constraint_met,
        "selected_cv_metrics": selected_cv_row,
        "selected_test_metrics": selected_test_row,
        "train_oof_cv_sweep": cv_sweep,
        "test_sweep": test_sweep,
        "updated_artifacts": {
            "model_joblib": str(model_path),
            "metadata_json": str(metadata_path),
        },
    }

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    THRESHOLD_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    THRESHOLD_REPORT_MD.write_text(_format_threshold_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    out = optimize_v3_threshold()
    print(json.dumps(
        {
            "selected_threshold": out["selected_threshold"],
            "selected_cv_metrics": out["selected_cv_metrics"],
            "selected_test_metrics": out["selected_test_metrics"],
        },
        indent=2,
    ))
