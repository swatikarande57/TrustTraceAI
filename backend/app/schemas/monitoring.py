"""Pydantic schemas for monitoring overview, logs, drift detection, and model performance."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.metrics import ModelMetricsResponse


class ActiveModelInfo(BaseModel):
    """Metadata of the currently active model in model_versions."""

    model_config = ConfigDict(from_attributes=True)

    version_name: str
    algorithm: str
    threshold: float
    model_path: str
    is_active: bool
    created_at: datetime


class MonitoringOverviewResponse(BaseModel):
    """Operational summary of live transactions, predictions, risk tiers, and alerts."""

    total_transactions: int
    verified_transactions: int
    unverified_transactions: int
    verified_fraud_count: int
    verified_legitimate_count: int
    total_predictions: int
    predicted_fraud_count: int
    predicted_legitimate_count: int
    fraud_prediction_rate: float
    average_fraud_probability: float | None
    risk_distribution: dict[str, int]
    active_model_version: str | None
    active_model: ActiveModelInfo | None = None
    latest_metrics: ModelMetricsResponse | None
    monitoring_log_counts: dict[str, int]


class MonitoringLogResponse(BaseModel):
    """Serialized monitoring event log entry."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    event_type: str
    severity: Literal["INFO", "WARNING", "CRITICAL"]
    description: str
    metric_value: float | None
    created_at: datetime


class MonitoringLogListResponse(BaseModel):
    """Paginated list of monitoring log entries."""

    total: int
    skip: int
    limit: int
    items: list[MonitoringLogResponse]


class FeatureDriftMetric(BaseModel):
    """Feature-level distribution shift summary computed via Population Stability Index (PSI)."""

    feature: str
    psi: float
    reference_mean: float
    current_mean: float
    reference_std: float
    current_std: float
    drifted: bool


class PredictionDriftSummary(BaseModel):
    """Prediction probability distribution shift summary when baseline & current data exist."""

    psi: float
    baseline_mean_probability: float
    current_mean_probability: float
    baseline_fraud_rate: float
    current_fraud_rate: float
    drifted: bool


class DriftReportResponse(BaseModel):
    """Feature and prediction drift analysis report."""

    reference_dataset: str
    reference_sample_count: int
    current_sample_count: int
    psi_threshold: float
    overall_drift_detected: bool
    max_psi: float
    drifted_feature_count: int
    drifted_features: list[str]
    features: list[FeatureDriftMetric]
    prediction_drift: PredictionDriftSummary | None = None
    checked_at: datetime


class PerformanceThresholds(BaseModel):
    """Configured minimum recall and maximum FPR alert thresholds."""

    min_recall: float = Field(..., ge=0.0, le=1.0)
    max_fpr: float = Field(..., ge=0.0, le=1.0)


class ModelPerformanceResponse(BaseModel):
    """Historical verified model performance trend and active degradation alerts."""

    model_version_filter: str | None
    verified_transactions_count: int
    total_evaluations: int
    thresholds: PerformanceThresholds
    latest_snapshot: ModelMetricsResponse | None
    degradation_alerts: list[str]
    history: list[ModelMetricsResponse]
