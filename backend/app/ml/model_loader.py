"""Thread-safe Joblib model & preprocessor loader with strict availability checks."""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.core.config import Settings, get_settings
from app.ml.preprocessing import prepare_feature_frame

logger = logging.getLogger("trusttraceai.ml.model_loader")


class ModelUnavailableError(Exception):
    """Raised when the trained ML model or preprocessing artifact cannot be loaded."""


@dataclass(frozen=True)
class LoadedModelArtifact:
    """Container holding a cached ML model, optional preprocessor, and metadata."""

    model: Any
    preprocessor: Any | None
    model_path: Path
    preprocessor_path: Path | None
    algorithm: str
    default_threshold: float
    model_mtime: float
    preprocessor_mtime: float | None


class ModelLoader:
    """Loads, caches, and executes inference using serialized Joblib ML artifacts."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str | None], LoadedModelArtifact] = {}

    @property
    def settings(self) -> Settings:
        """Return the Settings instance bound to this loader."""
        return self._settings

    def load_artifacts(
        self,
        model_path_override: str | None = None,
        preprocessor_path_override: str | None = None,
    ) -> LoadedModelArtifact:
        """Load model & preprocessor via Joblib, returning cached instances if unchanged."""
        model_rel = model_path_override or self._settings.MODEL_ARTIFACT_PATH
        preproc_rel = preprocessor_path_override or self._settings.PREPROCESSOR_ARTIFACT_PATH

        model_path = self._settings.resolve_project_path(model_rel)
        if not model_path.is_file():
            raise ModelUnavailableError(
                f"Trained model artifact not found at '{model_rel}'. "
                "Ensure a trained Joblib model is deployed before requesting predictions."
            )

        preproc_path: Path | None = None
        if preproc_rel:
            candidate = self._settings.resolve_project_path(preproc_rel)
            if candidate.is_file():
                preproc_path = candidate

        model_mtime = model_path.stat().st_mtime
        preproc_mtime = preproc_path.stat().st_mtime if preproc_path is not None else None
        cache_key = (str(model_path), str(preproc_path) if preproc_path else None)

        with self._lock:
            cached = self._cache.get(cache_key)
            if (
                cached is not None
                and cached.model_mtime == model_mtime
                and cached.preprocessor_mtime == preproc_mtime
            ):
                return cached

            try:
                loaded_obj = joblib.load(model_path)
            except Exception as exc:
                logger.error("Failed to deserialize model artifact '%s': %s", model_path, exc)
                raise ModelUnavailableError(
                    f"Failed to load model artifact from '{model_rel}'."
                ) from exc

            preprocessor: Any | None = None
            threshold = self._settings.DEFAULT_DECISION_THRESHOLD

            # Support either direct estimator/Pipeline or metadata dict bundle
            if isinstance(loaded_obj, dict):
                if "model" not in loaded_obj:
                    raise ModelUnavailableError(
                        "Serialized model dictionary bundle is missing required 'model' key."
                    )
                model = loaded_obj["model"]
                preprocessor = loaded_obj.get("preprocessor")
                if "threshold" in loaded_obj and loaded_obj["threshold"] is not None:
                    threshold = float(loaded_obj["threshold"])
                algorithm = str(loaded_obj.get("algorithm") or type(model).__name__)
            else:
                model = loaded_obj
                algorithm = type(model).__name__

            if preproc_path is not None and preprocessor is None:
                try:
                    preprocessor = joblib.load(preproc_path)
                except Exception as exc:
                    logger.error(
                        "Failed to deserialize preprocessor artifact '%s': %s",
                        preproc_path,
                        exc,
                    )
                    raise ModelUnavailableError(
                        f"Failed to load preprocessing pipeline from '{preproc_rel}'."
                    ) from exc

            artifact = LoadedModelArtifact(
                model=model,
                preprocessor=preprocessor,
                model_path=model_path,
                preprocessor_path=preproc_path,
                algorithm=algorithm,
                default_threshold=threshold,
                model_mtime=model_mtime,
                preprocessor_mtime=preproc_mtime,
            )
            self._cache[cache_key] = artifact
            logger.info(
                "Loaded ML model artifact (%s) from '%s'.",
                algorithm,
                model_path.name,
            )
            return artifact

    def predict_fraud_probability(
        self,
        artifact: LoadedModelArtifact,
        transaction_time: float,
        amount: float,
        features: dict[str, float],
    ) -> float:
        """Transform transaction inputs and compute fraud probability using predict_proba."""
        prepared = prepare_feature_frame(
            transaction_time=transaction_time,
            amount=amount,
            features=features,
            preprocessor=artifact.preprocessor,
            model=artifact.model,
        )

        model = artifact.model
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(prepared)
            probs_arr = np.asarray(probs, dtype=float)
            if probs_arr.ndim == 2 and probs_arr.shape[1] >= 2:
                prob = float(probs_arr[0, 1])
            else:
                prob = float(probs_arr.ravel()[0])
        elif hasattr(model, "decision_function"):
            score = float(np.asarray(model.decision_function(prepared), dtype=float).ravel()[0])
            prob = 1.0 / (1.0 + math.exp(-max(min(score, 500.0), -500.0)))
        else:
            raise ModelUnavailableError(
                f"Model '{artifact.algorithm}' does not support probability estimation (predict_proba)."
            )

        if not math.isfinite(prob):
            raise ModelUnavailableError("Model returned a non-finite probability value.")

        return float(min(max(prob, 0.0), 1.0))

    def clear_cache(self) -> None:
        """Clear cached model artifacts (useful in tests or manual reload)."""
        with self._lock:
            self._cache.clear()


_default_loader: ModelLoader | None = None
_loader_lock = threading.Lock()


def get_model_loader() -> ModelLoader:
    """Return the singleton ModelLoader dependency for FastAPI routes."""
    global _default_loader
    with _loader_lock:
        if _default_loader is None:
            _default_loader = ModelLoader(get_settings())
        return _default_loader
