"""Feature alignment and preprocessing pipeline integration for fraud inference."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

PCA_FEATURE_COLUMNS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))
CANONICAL_FEATURE_COLUMNS: tuple[str, ...] = ("Time", *PCA_FEATURE_COLUMNS, "Amount")


class PreprocessingError(Exception):
    """Raised when incoming transaction features cannot be prepared for inference."""


def build_raw_feature_dataframe(
    transaction_time: float,
    amount: float | Decimal,
    features: dict[str, float],
) -> pd.DataFrame:
    """Build a single-row DataFrame in canonical ULB order (Time, V1..V28, Amount)."""
    row: dict[str, float] = {"Time": float(transaction_time)}
    for col in PCA_FEATURE_COLUMNS:
        if col not in features:
            raise PreprocessingError(f"Missing required feature '{col}' for inference.")
        val = float(features[col])
        if not math.isfinite(val):
            raise PreprocessingError(f"Feature '{col}' contains non-finite value.")
        row[col] = val

    amount_val = float(amount)
    if not math.isfinite(row["Time"]) or not math.isfinite(amount_val):
        raise PreprocessingError("Transaction Time and Amount must be finite numbers.")
    row["Amount"] = amount_val

    return pd.DataFrame([row], columns=list(CANONICAL_FEATURE_COLUMNS))


def _align_dataframe_to_expected_columns(
    df: pd.DataFrame,
    transformer_or_model: Any,
) -> pd.DataFrame:
    """Align DataFrame columns to `feature_names_in_` if exposed by a scikit-learn artifact."""
    expected_cols = getattr(transformer_or_model, "feature_names_in_", None)
    if expected_cols is None:
        return df

    expected_list = [str(col) for col in expected_cols]
    missing = [col for col in expected_list if col not in df.columns]
    if missing:
        raise PreprocessingError(
            f"Loaded ML artifact requires features missing from input: {missing}"
        )
    return df[expected_list]


def prepare_dataframe_features(
    raw_df: pd.DataFrame,
    preprocessor: Any | None = None,
    model: Any | None = None,
) -> np.ndarray | pd.DataFrame:
    """Validate canonical columns on a batch/single DataFrame and apply preprocessing."""
    missing = [col for col in CANONICAL_FEATURE_COLUMNS if col not in raw_df.columns]
    if missing:
        raise PreprocessingError(f"Missing required feature columns for inference: {missing}")

    ordered_df = raw_df[list(CANONICAL_FEATURE_COLUMNS)].astype(float)
    if not np.all(np.isfinite(ordered_df.to_numpy(dtype=float))):
        raise PreprocessingError("Transaction features contain NaN or infinite values.")

    if preprocessor is not None:
        aligned_df = _align_dataframe_to_expected_columns(ordered_df, preprocessor)
        try:
            transformed = preprocessor.transform(aligned_df)
        except Exception as exc:
            raise PreprocessingError(
                f"Preprocessing pipeline transformation failed: {type(exc).__name__}"
            ) from exc

        arr = np.asarray(transformed, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise PreprocessingError("Preprocessed features contain NaN or infinite values.")

        # Preserve DataFrame column names when model expects feature_names_in_
        model_expected = getattr(model, "feature_names_in_", None) if model is not None else None
        if model_expected is not None and arr.ndim == 2 and arr.shape[1] == len(model_expected):
            return pd.DataFrame(arr, columns=[str(c) for c in model_expected])
        return arr

    if model is not None:
        return _align_dataframe_to_expected_columns(ordered_df, model)

    return ordered_df


def prepare_feature_frame(
    transaction_time: float,
    amount: float | Decimal,
    features: dict[str, float],
    preprocessor: Any | None = None,
    model: Any | None = None,
) -> np.ndarray | pd.DataFrame:
    """Build raw features and apply the matching saved preprocessing pipeline if present."""
    raw_df = build_raw_feature_dataframe(
        transaction_time=transaction_time,
        amount=amount,
        features=features,
    )
    return prepare_dataframe_features(raw_df=raw_df, preprocessor=preprocessor, model=model)

