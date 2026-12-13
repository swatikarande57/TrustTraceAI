# TrustTraceAI — Version 1 Baseline Logistic Regression Report

- **Generated At (UTC):** `2026-12-13T08:53:31.039125+00:00`
- **Model Version:** `v1.0-logistic`
- **Algorithm:** `LogisticRegression`
- **Training Samples:** `226,980`
- **Untouched Test Samples:** `56,746` (`95` fraud, `56,651` legitimate)
- **Training Duration (s):** `1.2459`
- **Decision Threshold:** `0.5`

## Evaluation Metrics (Untouched Test Set)
| Metric | Value |
|---|---|
| **PR-AUC** | `0.671939` |
| **Precision** | `0.056233` |
| **Recall** | `0.873684` |
| **F1-Score** | `0.105665` |
| **False Positive Rate (FPR)** | `0.024589` |
| **False Positives (FP)** | `1,393` |
| **False Negatives (FN)** | `12` |

## Confusion Matrix
| | Predicted Legitimate (0) | Predicted Fraud (1) |
|---|---|---|
| **Actual Legitimate (0)** | `55,258` (TN) | `1,393` (FP) |
| **Actual Fraud (1)** | `12` (FN) | `83` (TP) |

## Model Parameters
```json
{
  "C": 1.0,
  "class_weight": "balanced",
  "dual": false,
  "fit_intercept": true,
  "intercept_scaling": 1,
  "l1_ratio": null,
  "max_iter": 1000,
  "multi_class": "deprecated",
  "n_jobs": null,
  "penalty": "l2",
  "random_state": 42,
  "solver": "lbfgs",
  "tol": 0.0001,
  "verbose": 0,
  "warm_start": false,
  "n_iter_actual": [
    58
  ]
}
```

## Saved Artifacts
- **Model Artifact:** `D:\TrustTraceAI\TrustTraceAI\models\version_1\logistic_regression.joblib`
- **Metadata JSON:** `D:\TrustTraceAI\TrustTraceAI\models\version_1\metadata.json`
