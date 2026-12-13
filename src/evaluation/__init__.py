"""Offline evaluation metrics and reporting helpers for TrustTraceAI."""

from src.evaluation.metrics import (
    compute_evaluation_metrics,
    write_version_report,
)
from src.evaluation.threshold_optimization import optimize_v3_threshold

__all__ = [
    "compute_evaluation_metrics",
    "optimize_v3_threshold",
    "write_version_report",
]
