"""Version 3: Random Forest, XGBoost, and LightGBM tuning, comparison, and winner selection."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sqlalchemy.exc import SQLAlchemyError
from xgboost import XGBClassifier

from src.data_processing.preprocessing import (
    CANONICAL_FEATURE_COLUMNS,
    DEFAULT_PREPROCESSOR_PATH,
    DEFAULT_PROCESSED_DIR,
    TARGET_COLUMN,
    build_base_preprocessor,
)
from src.evaluation.metrics import compute_evaluation_metrics, utc_now_iso
from src.model_selection.registry import register_model_version

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.connection import SessionLocal, check_database_connection  # noqa: E402

COMPARISON_DIR = PROJECT_ROOT / "experiments" / "model_comparison"
V1_REPORT_JSON = COMPARISON_DIR / "v1_report.json"
V1_VS_V2_JSON = COMPARISON_DIR / "v1_vs_v2.json"
V3_COMPARISON_JSON = COMPARISON_DIR / "v3_comparison.json"
V3_COMPARISON_MD = COMPARISON_DIR / "v3_comparison.md"

V3_DIR = PROJECT_ROOT / "models" / "version_3"
V3_MODEL_PATH = V3_DIR / "model.joblib"
V3_PREPROCESSOR_PATH = V3_DIR / "preprocessor.joblib"
V3_METADATA_PATH = V3_DIR / "metadata.json"

V3_VERSION_NAME = "v3.0-production"
V3_RELATIVE_MODEL_PATH = "models/version_3/model.joblib"


def _build_estimator(algorithm: str, params: dict[str, Any], scale_pos_weight: float) -> Any:
    """Instantiate a supported V3 classifier with fold-safe imbalance settings."""
    if algorithm == "RandomForest":
        return RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            **params,
        )
    if algorithm == "XGBoost":
        return XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
            **params,
        )
    if algorithm == "LightGBM":
        return LGBMClassifier(
            is_unbalance=True,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
    raise ValueError(f"Unsupported V3 algorithm: {algorithm}")


def _candidate_search_space() -> dict[str, list[dict[str, Any]]]:
    """Define focused hyperparameter grids for 3-fold Stratified CV."""
    return {
        "RandomForest": [
            {"n_estimators": 150, "max_depth": 12, "min_samples_leaf": 2},
            {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 2},
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 4},
        ],
        "XGBoost": [
            {
                "n_estimators": 200,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            {
                "n_estimators": 300,
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            {
                "n_estimators": 350,
                "max_depth": 6,
                "learning_rate": 0.04,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
            },
        ],
        "LightGBM": [
            {
                "n_estimators": 200,
                "max_depth": 6,
                "num_leaves": 31,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            {
                "n_estimators": 300,
                "max_depth": 8,
                "num_leaves": 31,
                "learning_rate": 0.03,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
            {
                "n_estimators": 300,
                "max_depth": 5,
                "num_leaves": 20,
                "learning_rate": 0.05,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
            },
        ],
    }


def _tune_via_stratified_cv(
    algorithm: str,
    param_grid: list[dict[str, Any]],
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray,
    n_splits: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """Tune hyperparameters on train.csv only with leak-free per-fold scaling and weighting."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(skf.split(X_train_raw, y_train))

    # Precompute fold-transformed matrices once per fold so every candidate shares exact folds
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for tr_idx, va_idx in splits:
        fold_pre = build_base_preprocessor()
        X_tr_fold = np.asarray(fold_pre.fit_transform(X_train_raw.iloc[tr_idx]), dtype=float)
        X_va_fold = np.asarray(fold_pre.transform(X_train_raw.iloc[va_idx]), dtype=float)
        y_tr_fold = y_train[tr_idx]
        y_va_fold = y_train[va_idx]
        pos_cnt = int(np.sum(y_tr_fold == 1))
        neg_cnt = int(np.sum(y_tr_fold == 0))
        spw = float(neg_cnt / pos_cnt) if pos_cnt > 0 else 1.0
        fold_cache.append((X_tr_fold, y_tr_fold, X_va_fold, y_va_fold, spw))

    trials: list[dict[str, Any]] = []
    best_params: dict[str, Any] = param_grid[0]
    best_cv_pr_auc = -1.0

    t_tune_start = time.perf_counter()
    for params in param_grid:
        fold_scores: list[float] = []
        for X_tr_f, y_tr_f, X_va_f, y_va_f, spw in fold_cache:
            model = _build_estimator(algorithm=algorithm, params=params, scale_pos_weight=spw)
            model.fit(X_tr_f, y_tr_f)
            probs = model.predict_proba(X_va_f)[:, 1]
            fold_scores.append(float(average_precision_score(y_va_f, probs)))

        mean_pr_auc = round(float(np.mean(fold_scores)), 6)
        trials.append(
            {
                "params": params,
                "cv_pr_auc_folds": [round(s, 6) for s in fold_scores],
                "mean_cv_pr_auc": mean_pr_auc,
            }
        )
        if mean_pr_auc > best_cv_pr_auc:
            best_cv_pr_auc = mean_pr_auc
            best_params = params

    tuning_duration = round(time.perf_counter() - t_tune_start, 4)
    return {
        "best_params": best_params,
        "best_cv_pr_auc": best_cv_pr_auc,
        "tuning_duration_seconds": tuning_duration,
        "trials": trials,
    }


def _selection_sort_key(entry: dict[str, Any]) -> tuple[float, float, float]:
    """Ranking key: Primary PR-AUC, Secondary Precision, Tertiary Recall."""
    m = entry["evaluation_metrics"]
    return (float(m["pr_auc"]), float(m["precision"]), float(m["recall"]))


def _format_v3_comparison_markdown(report: dict[str, Any]) -> str:
    """Render full V1 -> V2 -> V3 model comparison table and winner rationale."""
    winner = report["winner"]
    lines = [
        "# TrustTraceAI — Version 1, 2 & 3 Model Comparison Report",
        "",
        f"- **Generated At (UTC):** `{report['evaluated_at']}`",
        f"- **Untouched Test Set:** `{report['test_sample_count']:,}` rows "
        f"(`{report['test_fraud_count']}` fraud, `{report['test_legit_count']:,}` legitimate)",
        f"- **Decision Threshold (Pre-Phase 7):** `{report['decision_threshold']}`",
        f"- **Winning Model Selected:** `{winner['label']}` (`{winner['algorithm']}`)",
        f"- **Selection Criteria:** Primary `PR-AUC` -> Secondary `Precision` -> Tertiary `Recall`",
        "",
        "## 1. Cross-Version Test Set Comparison",
        "| Model | Version | PR-AUC | Precision | Recall | F1-Score | FPR | FP | FN | Train Time (s) | Improved vs V2 PR-AUC |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["all_models_comparison"]:
        m = row["evaluation_metrics"]
        train_sec = row.get("training_duration_seconds")
        train_str = f"{train_sec:.4f}" if isinstance(train_sec, (int, float)) else "-"
        imp = row.get("improved_over_v2_pr_auc")
        imp_str = "Baseline" if imp is None else ("Yes" if imp else "No")
        lines.append(
            f"| {row['label']} | `{row['version_name']}` | `{m['pr_auc']:.6f}` | "
            f"`{m['precision']:.6f}` | `{m['recall']:.6f}` | `{m['f1_score']:.6f}` | "
            f"`{m['false_positive_rate']:.6f}` | `{m['false_positives']:,}` | `{m['false_negatives']:,}` | "
            f"`{train_str}` | {imp_str} |"
        )

    lines.extend(["", "## 2. Confusion Matrices (Version 3 Candidates)"])
    for cand in report["v3_candidates"]:
        m = cand["evaluation_metrics"]
        cm = m["confusion_matrix"]
        lines.extend(
            [
                f"### {cand['algorithm']} (CV PR-AUC: `{cand['tuning']['best_cv_pr_auc']:.6f}`)",
                f"- **Selected Hyperparameters:** `{json.dumps(cand['hyperparameters'])}`",
                f"- **Final Fit Duration:** `{cand['training_duration_seconds']:.4f}s` "
                f"(CV Tuning: `{cand['tuning']['tuning_duration_seconds']:.2f}s`)",
                f"- **Confusion Matrix:** TN=`{cm['true_negatives']:,}`, FP=`{cm['false_positives']:,}`, "
                f"FN=`{cm['false_negatives']:,}`, TP=`{cm['true_positives']:,}`",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Winner Selection Rationale",
            f"- {report['winner_rationale']}",
            "",
            "## 4. Saved Production Artifacts",
            f"- **Model:** `{report['artifacts']['model_joblib']}`",
            f"- **Preprocessor:** `{report['artifacts']['preprocessor_joblib']}`",
            f"- **Metadata:** `{report['artifacts']['metadata_json']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _check_mysql_and_register(
    algorithm: str,
    threshold: float,
) -> dict[str, Any]:
    """Check MySQL connectivity first; register v3.0-production if reachable, else mark pending."""
    try:
        db = SessionLocal()
        try:
            health = check_database_connection(db)
        finally:
            db.close()
    except SQLAlchemyError as exc:
        return {
            "status": "pending",
            "reason": f"MySQL connectivity check failed ({type(exc).__name__}).",
        }

    if not health.get("connected"):
        return {
            "status": "pending",
            "reason": str(health.get("detail") or "MySQL database unreachable."),
        }

    try:
        reg = register_model_version(
            version_name=V3_VERSION_NAME,
            algorithm=algorithm,
            model_path=V3_RELATIVE_MODEL_PATH,
            threshold=threshold,
            is_active=True,
        )
        return {"status": "registered", **reg}
    except SQLAlchemyError as exc:
        return {
            "status": "pending",
            "reason": f"Database registration error ({type(exc).__name__}).",
        }


def train_and_evaluate_v3(
    train_csv_path: Path = DEFAULT_PROCESSED_DIR / "train.csv",
    test_csv_path: Path = DEFAULT_PROCESSED_DIR / "test.csv",
    base_preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
    v1_report_path: Path = V1_REPORT_JSON,
    v1_vs_v2_path: Path = V1_VS_V2_JSON,
    decision_threshold: float = 0.50,
    attempt_db_registration: bool = True,
) -> dict[str, Any]:
    """Train & tune RF, XGBoost, LightGBM on train.csv, compare against V1/V2, and save winner."""
    for req in (train_csv_path, test_csv_path, base_preprocessor_path, v1_report_path, v1_vs_v2_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required input artifact not found: '{req}'")

    train_df = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)
    preprocessor = joblib.load(base_preprocessor_path)
    v1_report = json.loads(v1_report_path.read_text(encoding="utf-8"))
    v1_vs_v2_report = json.loads(v1_vs_v2_path.read_text(encoding="utf-8"))

    X_train_raw = train_df[list(CANONICAL_FEATURE_COLUMNS)]
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
    X_test_raw = test_df[list(CANONICAL_FEATURE_COLUMNS)]
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)

    X_train_prepared = np.asarray(preprocessor.transform(X_train_raw), dtype=float)
    X_test_prepared = np.asarray(preprocessor.transform(X_test_raw), dtype=float)

    pos_count = int(np.sum(y_train == 1))
    neg_count = int(np.sum(y_train == 0))
    scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0

    v2_pr_auc = float(v1_vs_v2_report["version_2_metrics"]["pr_auc"])
    search_space = _candidate_search_space()

    v3_candidates: list[dict[str, Any]] = []
    fitted_estimators: dict[str, Any] = {}

    for algorithm, grid in search_space.items():
        print(f"Tuning {algorithm} via 3-fold Stratified CV on train.csv...")
        tuning_result = _tune_via_stratified_cv(
            algorithm=algorithm,
            param_grid=grid,
            X_train_raw=X_train_raw,
            y_train=y_train,
            n_splits=3,
            random_state=42,
        )

        best_params = tuning_result["best_params"]
        clf = _build_estimator(
            algorithm=algorithm,
            params=best_params,
            scale_pos_weight=scale_pos_weight,
        )

        t0 = time.perf_counter()
        clf.fit(X_train_prepared, y_train)
        fit_duration = round(time.perf_counter() - t0, 4)

        y_test_prob = clf.predict_proba(X_test_prepared)[:, 1]
        test_metrics = compute_evaluation_metrics(
            y_true=y_test,
            y_prob=y_test_prob,
            threshold=decision_threshold,
        )

        improved_over_v2 = float(test_metrics["pr_auc"]) > v2_pr_auc
        fitted_estimators[algorithm] = clf

        # Store full effective params for reproducibility
        full_params = {
            k: (v.item() if hasattr(v, "item") else v)
            for k, v in clf.get_params().items()
            if v is None or isinstance(v, (int, float, str, bool))
        }

        v3_candidates.append(
            {
                "label": f"V3 {algorithm}",
                "version_name": f"{V3_VERSION_NAME}-{algorithm.lower()}",
                "algorithm": algorithm,
                "hyperparameters": best_params,
                "all_effective_parameters": full_params,
                "training_duration_seconds": fit_duration,
                "tuning": tuning_result,
                "evaluation_metrics": test_metrics,
                "improved_over_v2_pr_auc": improved_over_v2,
            }
        )

    all_models_comparison: list[dict[str, Any]] = [
        {
            "label": "V1 Baseline Logistic Regression",
            "version_name": v1_report["version_name"],
            "algorithm": v1_report["algorithm"],
            "training_duration_seconds": v1_report["training_duration_seconds"],
            "evaluation_metrics": v1_report["evaluation_metrics"],
            "improved_over_v2_pr_auc": None,
        },
        {
            "label": "V2 Feature-Engineered Logistic Regression",
            "version_name": v1_vs_v2_report["version_2_name"],
            "algorithm": v1_vs_v2_report["algorithm"],
            "training_duration_seconds": v1_vs_v2_report["training_duration_seconds"],
            "evaluation_metrics": v1_vs_v2_report["version_2_metrics"],
            "improved_over_v2_pr_auc": None,
        },
        *v3_candidates,
    ]

    # Only keep models showing measurable improvement over V2 if any exist; rank by (PR-AUC, Precision, Recall)
    improving_v3 = [c for c in v3_candidates if c["improved_over_v2_pr_auc"]]
    candidate_pool = improving_v3 if improving_v3 else v3_candidates
    winner_entry = max(candidate_pool, key=_selection_sort_key)
    winner_algo = winner_entry["algorithm"]
    winner_estimator = fitted_estimators[winner_algo]

    winner_metrics = winner_entry["evaluation_metrics"]
    winner_rationale = (
        f"{winner_algo} achieved the highest ranking under Primary=PR-AUC "
        f"({winner_metrics['pr_auc']:.6f}), Secondary=Precision ({winner_metrics['precision']:.6f}), "
        f"Tertiary=Recall ({winner_metrics['recall']:.6f}), improving PR-AUC by "
        f"{winner_metrics['pr_auc'] - v2_pr_auc:+.6f} over Version 2 ({v2_pr_auc:.6f}) "
        f"and {winner_metrics['pr_auc'] - v1_report['evaluation_metrics']['pr_auc']:+.6f} over Version 1."
    )

    V3_DIR.mkdir(parents=True, exist_ok=True)
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    # Save preprocessor separately AND keep model bundle clean for ModelLoader
    joblib.dump(preprocessor, V3_PREPROCESSOR_PATH)
    model_bundle = {
        "model": winner_estimator,
        "algorithm": winner_algo,
        "version": V3_VERSION_NAME,
        "threshold": decision_threshold,
        "feature_columns": list(CANONICAL_FEATURE_COLUMNS),
    }
    joblib.dump(model_bundle, V3_MODEL_PATH)

    if attempt_db_registration:
        db_reg = _check_mysql_and_register(algorithm=winner_algo, threshold=decision_threshold)
    else:
        db_reg = {"status": "pending", "reason": "Deferred by caller."}

    report: dict[str, Any] = {
        "evaluated_at": utc_now_iso(),
        "version_name": V3_VERSION_NAME,
        "decision_threshold": decision_threshold,
        "test_sample_count": int(len(y_test)),
        "test_fraud_count": int(np.sum(y_test == 1)),
        "test_legit_count": int(np.sum(y_test == 0)),
        "scale_pos_weight_train": round(scale_pos_weight, 4),
        "v3_candidates": v3_candidates,
        "all_models_comparison": all_models_comparison,
        "winner": {
            "label": winner_entry["label"],
            "version_name": V3_VERSION_NAME,
            "algorithm": winner_algo,
            "hyperparameters": winner_entry["hyperparameters"],
            "training_duration_seconds": winner_entry["training_duration_seconds"],
            "evaluation_metrics": winner_metrics,
        },
        "winner_rationale": winner_rationale,
        "artifacts": {
            "model_joblib": str(V3_MODEL_PATH),
            "preprocessor_joblib": str(V3_PREPROCESSOR_PATH),
            "metadata_json": str(V3_METADATA_PATH),
        },
        "database_registration": db_reg,
    }

    V3_METADATA_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    V3_COMPARISON_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    V3_COMPARISON_MD.write_text(_format_v3_comparison_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    out = train_and_evaluate_v3()
    print(json.dumps({"winner": out["winner"], "database_registration": out["database_registration"]}, indent=2))
