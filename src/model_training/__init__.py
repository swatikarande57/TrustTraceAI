"""Model training modules across progressive ML versions (V1, V2, V3)."""

from src.model_training.train_v1_baseline import train_and_evaluate_v1
from src.model_training.train_v2_feature_engineered import train_and_evaluate_v2
from src.model_training.train_v3_advanced import train_and_evaluate_v3

__all__ = [
    "train_and_evaluate_v1",
    "train_and_evaluate_v2",
    "train_and_evaluate_v3",
]
