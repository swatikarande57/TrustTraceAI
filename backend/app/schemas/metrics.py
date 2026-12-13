"""Pydantic schemas for model evaluation metrics and confusion matrix outputs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


class EvaluateMetricsRequest(BaseModel):
    """Request payload for running model evaluation against verified ground truth."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["database", "dataset"] = Field(
        default="database",
        description=(
            "Evaluation data source: 'database' evaluates persisted predictions joined with "
            "verified transactions.actual_class; 'dataset' evaluates an untouched imbalanced test CSV."
        ),
    )
    model_version: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Target model version tag. Defaults to active DB model version or settings.",
    )
    dataset_path: str | None = Field(
        default=None,
        min_length=1,
        max_length=512,
        description="Project-relative CSV path when source='dataset' (must contain Time, V1-V28, Amount, Class).",
    )

    @model_validator(mode="after")
    def validate_source_options(self) -> "EvaluateMetricsRequest":
        """Ensure dataset_path is provided if and only if source='dataset'."""
        if self.source == "dataset" and not self.dataset_path:
            raise ValueError("dataset_path is required when source is 'dataset'.")
        if self.source == "database" and self.dataset_path is not None:
            raise ValueError("dataset_path can only be provided when source is 'dataset'.")
        return self


class ModelMetricsResponse(BaseModel):
    """Serialized evaluation metrics record including confusion matrix breakdown."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    model_version: str
    precision_score: float
    recall_score: float
    f1_score: float
    false_positive_rate: float
    pr_auc: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    evaluated_at: datetime

    @computed_field
    @property
    def sample_count(self) -> int:
        """Total number of verified samples evaluated."""
        return (
            self.true_positives
            + self.false_positives
            + self.true_negatives
            + self.false_negatives
        )

    @computed_field
    @property
    def confusion_matrix(self) -> dict[str, int]:
        """Structured 2x2 confusion matrix counts."""
        return {
            "true_negatives": self.true_negatives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "true_positives": self.true_positives,
        }


class ModelMetricsListResponse(BaseModel):
    """Paginated list of evaluation metrics snapshots."""

    total: int
    skip: int
    limit: int
    items: list[ModelMetricsResponse]
