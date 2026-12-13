"""Domain-valid feature engineering and CV-based selection for credit card fraud detection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_processing.preprocessing import (
    CANONICAL_FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_base_preprocessor,
)
from src.data_processing.validation import PCA_COLUMNS
from src.evaluation.metrics import compute_evaluation_metrics

SECONDS_PER_DAY = 86400.0
BASE_ENGINEERED_CANDIDATES: tuple[str, ...] = (
    "log_amount",
    "is_zero_amount",
    "time_hour_sin",
    "time_hour_cos",
    "pca_l2_norm",
    "pca_abs_max",
)


def _ensure_canonical_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Convert DataFrame or canonical 30-column ndarray to a DataFrame with expected columns."""
    if isinstance(X, pd.DataFrame):
        missing = [c for c in CANONICAL_FEATURE_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Input DataFrame is missing canonical columns: {missing}")
        return X[list(CANONICAL_FEATURE_COLUMNS)]

    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != len(CANONICAL_FEATURE_COLUMNS):
        raise ValueError(
            f"Expected 2D input with {len(CANONICAL_FEATURE_COLUMNS)} columns, got shape {arr.shape}."
        )
    return pd.DataFrame(arr, columns=list(CANONICAL_FEATURE_COLUMNS))


def build_candidate_feature_frame(
    df: pd.DataFrame,
    top_pca_cols: tuple[str, ...],
) -> pd.DataFrame:
    """Compute valid per-row engineered features without using future rows or test statistics."""
    canon = _ensure_canonical_dataframe(df)
    amount = np.maximum(canon["Amount"].to_numpy(dtype=float), 0.0)
    time_sec = np.maximum(canon["Time"].to_numpy(dtype=float), 0.0)
    pca_matrix = canon[list(PCA_COLUMNS)].to_numpy(dtype=float)

    hour_angle = 2.0 * np.pi * ((time_sec % SECONDS_PER_DAY) / SECONDS_PER_DAY)

    cols: dict[str, np.ndarray] = {
        "log_amount": np.log1p(amount),
        "is_zero_amount": (amount == 0.0).astype(float),
        "time_hour_sin": np.sin(hour_angle),
        "time_hour_cos": np.cos(hour_angle),
        "pca_l2_norm": np.linalg.norm(pca_matrix, axis=1),
        "pca_abs_max": np.max(np.abs(pca_matrix), axis=1),
    }

    # Include non-linear quadratic and pairwise interaction candidates for top train-correlated PCA axes
    for col in top_pca_cols:
        vals = canon[col].to_numpy(dtype=float)
        cols[f"{col}_sq"] = vals * vals

    if len(top_pca_cols) >= 2:
        c0, c1 = top_pca_cols[0], top_pca_cols[1]
        cols[f"{c0}_x_{c1}"] = (
            canon[c0].to_numpy(dtype=float) * canon[c1].to_numpy(dtype=float)
        )
    if len(top_pca_cols) >= 3:
        c0, c2 = top_pca_cols[0], top_pca_cols[2]
        cols[f"{c0}_x_{c2}"] = (
            canon[c0].to_numpy(dtype=float) * canon[c2].to_numpy(dtype=float)
        )

    return pd.DataFrame(cols, index=canon.index)


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer computing a fixed, validated subset of engineered features."""

    def __init__(
        self,
        selected_features: tuple[str, ...] = (),
        top_pca_cols: tuple[str, ...] = (),
    ) -> None:
        self.selected_features = tuple(selected_features)
        self.top_pca_cols = tuple(top_pca_cols)

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "FraudFeatureEngineer":
        """Stateless fit preserving input column names for backend alignment."""
        canon = _ensure_canonical_dataframe(X)
        self.feature_names_in_ = np.asarray(list(CANONICAL_FEATURE_COLUMNS), dtype=object)
        self.n_features_in_ = canon.shape[1]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute only the selected engineered features in deterministic order."""
        if not self.selected_features:
            canon = _ensure_canonical_dataframe(X)
            return np.empty((len(canon), 0), dtype=float)

        candidates = build_candidate_feature_frame(
            _ensure_canonical_dataframe(X),
            top_pca_cols=self.top_pca_cols,
        )
        missing = [feat for feat in self.selected_features if feat not in candidates.columns]
        if missing:
            raise ValueError(f"Requested engineered features not produced: {missing}")
        return candidates[list(self.selected_features)].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return engineered feature names."""
        return np.asarray(self.selected_features, dtype=object)


def build_v2_preprocessor(
    base_preprocessor: Any,
    selected_features: tuple[str, ...],
    top_pca_cols: tuple[str, ...],
) -> FeatureUnion:
    """Compose the train-fitted base preprocessor with scaled selected engineered features."""
    if not selected_features:
        return FeatureUnion([("base", base_preprocessor)])

    eng_pipeline = Pipeline(
        steps=[
            (
                "engineer",
                FraudFeatureEngineer(
                    selected_features=selected_features,
                    top_pca_cols=top_pca_cols,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    return FeatureUnion(
        transformer_list=[
            ("base", base_preprocessor),
            ("engineered", eng_pipeline),
        ]
    )


def analyze_train_correlations(
    train_df: pd.DataFrame,
    top_n_pca: int = 3,
) -> dict[str, Any]:
    """Analyze Pearson correlations on train.csv only and determine top PCA axes for candidates."""
    y = train_df[TARGET_COLUMN].astype(float)
    pca_corrs = (
        train_df[list(PCA_COLUMNS)]
        .corrwith(y)
        .dropna()
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    top_pca_cols = tuple(str(col) for col in pca_corrs.index[:top_n_pca])

    candidates_df = build_candidate_feature_frame(train_df, top_pca_cols=top_pca_cols)
    cand_corrs = (
        candidates_df.corrwith(y)
        .dropna()
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    all_raw_corrs = (
        train_df[list(CANONICAL_FEATURE_COLUMNS)]
        .corrwith(y)
        .dropna()
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    return {
        "top_pca_axes_for_candidates": list(top_pca_cols),
        "top_base_feature_target_correlations": {
            str(k): round(float(v), 6) for k, v in all_raw_corrs.head(10).items()
        },
        "candidate_feature_target_correlations": {
            str(k): round(float(v), 6) for k, v in cand_corrs.items()
        },
    }


def _evaluate_cv_features(
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray,
    selected_features: tuple[str, ...],
    top_pca_cols: tuple[str, ...],
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """Run Stratified K-Fold CV strictly inside train.csv with per-fold preprocessing fit."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(y_train), dtype=float)

    for fold_train_idx, fold_val_idx in skf.split(X_train_raw, y_train):
        X_tr = X_train_raw.iloc[fold_train_idx]
        y_tr = y_train[fold_train_idx]
        X_va = X_train_raw.iloc[fold_val_idx]

        # Fit base scaler strictly on fold training split to prevent intra-train CV leakage
        fold_base = build_base_preprocessor()
        fold_base.fit(X_tr)

        fold_union = build_v2_preprocessor(
            base_preprocessor=fold_base,
            selected_features=selected_features,
            top_pca_cols=top_pca_cols,
        )
        X_tr_feat = fold_union.fit_transform(X_tr)
        X_va_feat = fold_union.transform(X_va)

        clf = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=random_state,
        )
        clf.fit(X_tr_feat, y_tr)
        oof_probs[fold_val_idx] = clf.predict_proba(X_va_feat)[:, 1]

    metrics = compute_evaluation_metrics(y_true=y_train, y_prob=oof_probs, threshold=0.50)
    return {
        "pr_auc": float(metrics["pr_auc"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1_score": float(metrics["f1_score"]),
        "false_positive_rate": float(metrics["false_positive_rate"]),
    }


def select_valuable_features_cv(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    min_delta: float = 1e-4,
) -> dict[str, Any]:
    """Forward-select only engineered features that measurably improve CV validation metrics."""
    X_train_raw = train_df[list(CANONICAL_FEATURE_COLUMNS)]
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)

    corr_info = analyze_train_correlations(train_df, top_n_pca=3)
    top_pca_cols = tuple(corr_info["top_pca_axes_for_candidates"])
    all_candidates = list(build_candidate_feature_frame(X_train_raw.iloc[:2], top_pca_cols).columns)

    baseline_cv = _evaluate_cv_features(
        X_train_raw=X_train_raw,
        y_train=y_train,
        selected_features=(),
        top_pca_cols=top_pca_cols,
        n_splits=n_splits,
        random_state=random_state,
    )

    # First screen each candidate individually vs baseline CV, then greedy forward addition
    screening_results: list[dict[str, Any]] = []
    promising: list[str] = []
    for feat in all_candidates:
        cv_scores = _evaluate_cv_features(
            X_train_raw=X_train_raw,
            y_train=y_train,
            selected_features=(feat,),
            top_pca_cols=top_pca_cols,
            n_splits=n_splits,
            random_state=random_state,
        )
        delta_pr_auc = round(cv_scores["pr_auc"] - baseline_cv["pr_auc"], 6)
        delta_f1 = round(cv_scores["f1_score"] - baseline_cv["f1_score"], 6)
        delta_prec = round(cv_scores["precision"] - baseline_cv["precision"], 6)
        delta_rec = round(cv_scores["recall"] - baseline_cv["recall"], 6)

        improves_pr_auc = delta_pr_auc >= min_delta
        improves_other_without_pr_drop = (
            cv_scores["pr_auc"] >= baseline_cv["pr_auc"] - min_delta
            and (delta_f1 >= min_delta or delta_prec >= min_delta or delta_rec >= min_delta)
        )
        passed_individual = improves_pr_auc or improves_other_without_pr_drop
        if passed_individual:
            promising.append(feat)

        screening_results.append(
            {
                "feature": feat,
                "cv_metrics": cv_scores,
                "delta_vs_baseline": {
                    "pr_auc": delta_pr_auc,
                    "precision": delta_prec,
                    "recall": delta_rec,
                    "f1_score": delta_f1,
                },
                "passed_individual_screen": passed_individual,
            }
        )

    # Greedy forward selection optimizing primary PR-AUC (tie-break F1)
    promising.sort(
        key=lambda f: next(
            r["cv_metrics"]["pr_auc"] for r in screening_results if r["feature"] == f
        ),
        reverse=True,
    )

    kept: list[str] = []
    rejected: list[dict[str, str]] = []
    current_best = dict(baseline_cv)

    for item in screening_results:
        if not item["passed_individual_screen"]:
            rejected.append(
                {
                    "feature": item["feature"],
                    "reason": (
                        f"Did not improve CV validation metrics (delta PR-AUC={item['delta_vs_baseline']['pr_auc']:+.6f}, "
                        f"F1={item['delta_vs_baseline']['f1_score']:+.6f})."
                    ),
                }
            )

    for feat in promising:
        trial_features = tuple([*kept, feat])
        trial_scores = _evaluate_cv_features(
            X_train_raw=X_train_raw,
            y_train=y_train,
            selected_features=trial_features,
            top_pca_cols=top_pca_cols,
            n_splits=n_splits,
            random_state=random_state,
        )
        pr_gain = trial_scores["pr_auc"] - current_best["pr_auc"]
        f1_gain = trial_scores["f1_score"] - current_best["f1_score"]
        rec_gain = trial_scores["recall"] - current_best["recall"]
        prec_gain = trial_scores["precision"] - current_best["precision"]

        # Accept if primary PR-AUC improves meaningfully, or ties PR-AUC while improving F1/Precision/Recall
        if pr_gain >= min_delta or (
            pr_gain >= -min_delta and (f1_gain >= min_delta or prec_gain >= min_delta or rec_gain >= min_delta)
        ):
            kept.append(feat)
            current_best = trial_scores
        else:
            rejected.append(
                {
                    "feature": feat,
                    "reason": (
                        f"Redundant/non-beneficial in greedy forward CV (delta PR-AUC={pr_gain:+.6f}, "
                        f"F1={f1_gain:+.6f} when combined with {kept})."
                    ),
                }
            )

    return {
        "cv_folds": n_splits,
        "correlation_analysis": corr_info,
        "baseline_cv_metrics": baseline_cv,
        "selected_features": kept,
        "selected_cv_metrics": current_best,
        "rejected_features": rejected,
        "individual_screening": screening_results,
    }
