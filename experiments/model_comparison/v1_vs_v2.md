# TrustTraceAI — Version 1 vs Version 2 Comparison Report

- **Generated At (UTC):** `2026-12-13T09:14:20.677198+00:00`
- **Version 1:** `v1.0-logistic` (30 base features)
- **Version 2:** `v2.0-feature-engineered` (34 features)
- **Untouched Test Set:** `56,746` samples (`95` fraud, `56,651` legitimate)
- **V2 Training Duration (s):** `1.3353`

## 1. Version 1 vs Version 2 Test Metrics Comparison
| Metric | Version 1 (`v1.0-logistic`) | Version 2 (`v2.0-feature-engineered`) | Delta (V2 - V1) |
|---|---|---|---|
| **PR-AUC** | `0.671939` | `0.706599` | `+0.034660` |
| **Precision** | `0.056233` | `0.053876` | `-0.002357` |
| **Recall** | `0.873684` | `0.863158` | `-0.010526` |
| **F1-Score** | `0.105665` | `0.101422` | `-0.004243` |
| **False Positive Rate (FPR)** | `0.024589` | `0.025419` | `+0.000830` |
| **False Positives (FP)** | `1,393` | `1,440` | `+47` |
| **False Negatives (FN)** | `12` | `13` | `+1` |

## 2. Confusion Matrix Comparison
### Version 1 (`v1.0-logistic`)
- TN=`55,258`, FP=`1,393`, FN=`12`, TP=`83`

### Version 2 (`v2.0-feature-engineered`)
- TN=`55,211`, FP=`1,440`, FN=`13`, TP=`82`

## 3. Feature Selection & Engineering (Train-Only 5-Fold Stratified CV)
- **Baseline CV PR-AUC:** `0.738076`
- **Selected Features CV PR-AUC:** `0.759083`
- **Kept Engineered Features (4):** `['pca_l2_norm', 'V12_sq', 'V17_x_V12', 'time_hour_sin']`

### Removed / Rejected Candidate Features
- `log_amount` — Did not improve CV validation metrics (delta PR-AUC=-0.000092, F1=-0.000054).
- `is_zero_amount` — Did not improve CV validation metrics (delta PR-AUC=-0.001705, F1=-0.000339).
- `V17_sq` — Did not improve CV validation metrics (delta PR-AUC=-0.010774, F1=-0.008665).
- `V14_sq` — Did not improve CV validation metrics (delta PR-AUC=-0.011587, F1=-0.009305).
- `V17_x_V14` — Did not improve CV validation metrics (delta PR-AUC=-0.002574, F1=-0.001869).
- `pca_abs_max` — Redundant/non-beneficial in greedy forward CV (delta PR-AUC=-0.004416, F1=+0.000068 when combined with ['pca_l2_norm', 'V12_sq']).
- `time_hour_cos` — Redundant/non-beneficial in greedy forward CV (delta PR-AUC=-0.001839, F1=+0.000302 when combined with ['pca_l2_norm', 'V12_sq', 'V17_x_V12', 'time_hour_sin']).

## 4. Train-Set Correlation Analysis (Top Candidate Correlations with Class)
| Feature | Pearson Correlation with Class |
|---|---|
| `V14_sq` | `+0.587104` |
| `V17_x_V12` | `+0.543741` |
| `V17_x_V14` | `+0.542763` |
| `V17_sq` | `+0.539061` |
| `V12_sq` | `+0.527421` |
| `pca_l2_norm` | `+0.260832` |
| `pca_abs_max` | `+0.205120` |
| `is_zero_amount` | `+0.021329` |
| `time_hour_sin` | `+0.012969` |
| `log_amount` | `-0.008211` |
| `time_hour_cos` | `+0.003609` |

## 5. Top 15 Features by Logistic Regression Coefficient Magnitude
| Rank | Feature | Coefficient | Abs Importance |
|---|---|---|---|
| 1 | `V12` | `-2.216992` | `2.216992` |
| 2 | `pca_l2_norm` | `-2.076451` | `2.076451` |
| 3 | `V14` | `-2.034167` | `2.034167` |
| 4 | `V10` | `-1.433734` | `1.433734` |
| 5 | `V17` | `-1.409035` | `1.409035` |
| 6 | `V4` | `+1.320541` | `1.320541` |
| 7 | `V8` | `-0.997250` | `0.997250` |
| 8 | `V16` | `-0.962228` | `0.962228` |
| 9 | `V22` | `+0.960013` | `0.960013` |
| 10 | `Time` | `-0.908801` | `0.908801` |
| 11 | `V11` | `+0.870218` | `0.870218` |
| 12 | `V20` | `-0.766536` | `0.766536` |
| 13 | `V7` | `-0.688815` | `0.688815` |
| 14 | `V15` | `-0.645229` | `0.645229` |
| 15 | `V9` | `-0.634005` | `0.634005` |

## 6. Saved Artifacts
- **Model Bundle:** `D:\TrustTraceAI\TrustTraceAI\models\version_2\logistic_regression_feature_engineered.joblib`
- **Metadata JSON:** `D:\TrustTraceAI\TrustTraceAI\models\version_2\metadata.json`
