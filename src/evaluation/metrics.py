"""Reusable offline binary classification evaluation and report generation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_evaluation_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, FPR, PR-AUC (from probabilities), and Confusion Matrix."""
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be strictly between 0 and 1.")

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    precision = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    pos_count = int(np.sum(y_true_arr == 1))
    neg_count = int(np.sum(y_true_arr == 0))
    if pos_count == 0:
        pr_auc = 0.0
    elif neg_count == 0:
        pr_auc = 1.0
    else:
        pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))

    return {
        "threshold": round(float(threshold), 6),
        "sample_count": int(y_true_arr.size),
        "actual_positive_count": pos_count,
        "actual_negative_count": neg_count,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "false_positive_rate": round(fpr, 6),
        "pr_auc": round(min(max(pr_auc, 0.0), 1.0), 6),
        "confusion_matrix": {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        },
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "true_negatives": tn,
    }


def write_version_report(
    report: dict[str, Any],
    json_path: Path,
    md_path: Path,
    title: str,
) -> tuple[Path, Path]:
    """Persist structured JSON and Markdown model evaluation reports."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    metrics = report["evaluation_metrics"]
    cm = metrics["confusion_matrix"]
    params = report["model_parameters"]
    lines = [
        f"# {title}",
        "",
        f"- **Generated At (UTC):** `{report['evaluated_at']}`",
        f"- **Model Version:** `{report['version_name']}`",
        f"- **Algorithm:** `{report['algorithm']}`",
        f"- **Training Samples:** `{report['training_samples']:,}`",
        f"- **Untouched Test Samples:** `{metrics['sample_count']:,}` "
        f"(`{metrics['actual_positive_count']}` fraud, `{metrics['actual_negative_count']:,}` legitimate)",
        f"- **Training Duration (s):** `{report['training_duration_seconds']:.4f}`",
        f"- **Decision Threshold:** `{metrics['threshold']}`",
        "",
        "## Evaluation Metrics (Untouched Test Set)",
        "| Metric | Value |",
        "|---|---|",
        f"| **PR-AUC** | `{metrics['pr_auc']:.6f}` |",
        f"| **Precision** | `{metrics['precision']:.6f}` |",
        f"| **Recall** | `{metrics['recall']:.6f}` |",
        f"| **F1-Score** | `{metrics['f1_score']:.6f}` |",
        f"| **False Positive Rate (FPR)** | `{metrics['false_positive_rate']:.6f}` |",
        f"| **False Positives (FP)** | `{metrics['false_positives']:,}` |",
        f"| **False Negatives (FN)** | `{metrics['false_negatives']:,}` |",
        "",
        "## Confusion Matrix",
        "| | Predicted Legitimate (0) | Predicted Fraud (1) |",
        "|---|---|---|",
        f"| **Actual Legitimate (0)** | `{cm['true_negatives']:,}` (TN) | `{cm['false_positives']:,}` (FP) |",
        f"| **Actual Fraud (1)** | `{cm['false_negatives']:,}` (FN) | `{cm['true_positives']:,}` (TP) |",
        "",
        "## Model Parameters",
        "```json",
        json.dumps(params, indent=2),
        "```",
        "",
        "## Saved Artifacts",
        f"- **Model Artifact:** `{report['artifacts']['model_joblib']}`",
        f"- **Metadata JSON:** `{report['artifacts']['metadata_json']}`",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()
