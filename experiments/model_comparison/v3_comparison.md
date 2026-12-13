# TrustTraceAI — Version 1, 2 & 3 Model Comparison Report

- **Generated At (UTC):** `2026-12-13T10:00:37.379031+00:00`
- **Untouched Test Set:** `56,746` rows (`95` fraud, `56,651` legitimate)
- **Decision Threshold (Pre-Phase 7):** `0.5`
- **Winning Model Selected:** `V3 XGBoost` (`XGBoost`)
- **Selection Criteria:** Primary `PR-AUC` -> Secondary `Precision` -> Tertiary `Recall`

## 1. Cross-Version Test Set Comparison
| Model | Version | PR-AUC | Precision | Recall | F1-Score | FPR | FP | FN | Train Time (s) | Improved vs V2 PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| V1 Baseline Logistic Regression | `v1.0-logistic` | `0.671939` | `0.056233` | `0.873684` | `0.105665` | `0.024589` | `1,393` | `12` | `1.2459` | Baseline |
| V2 Feature-Engineered Logistic Regression | `v2.0-feature-engineered` | `0.706599` | `0.053876` | `0.863158` | `0.101422` | `0.025419` | `1,440` | `13` | `1.3353` | Baseline |
| V3 RandomForest | `v3.0-production-randomforest` | `0.813713` | `0.933333` | `0.736842` | `0.823529` | `0.000088` | `5` | `25` | `49.6088` | Yes |
| V3 XGBoost | `v3.0-production-xgboost` | `0.817132` | `0.913580` | `0.778947` | `0.840909` | `0.000124` | `7` | `21` | `4.2275` | Yes |
| V3 LightGBM | `v3.0-production-lightgbm` | `0.379418` | `0.591304` | `0.715789` | `0.647619` | `0.000830` | `47` | `27` | `2.2414` | No |

## 2. Confusion Matrices (Version 3 Candidates)
### RandomForest (CV PR-AUC: `0.834570`)
- **Selected Hyperparameters:** `{"n_estimators": 200, "max_depth": null, "min_samples_leaf": 4}`
- **Final Fit Duration:** `49.6088s` (CV Tuning: `194.26s`)
- **Confusion Matrix:** TN=`56,646`, FP=`5`, FN=`25`, TP=`70`

### XGBoost (CV PR-AUC: `0.848558`)
- **Selected Hyperparameters:** `{"n_estimators": 350, "max_depth": 6, "learning_rate": 0.04, "subsample": 0.85, "colsample_bytree": 0.8}`
- **Final Fit Duration:** `4.2275s` (CV Tuning: `22.60s`)
- **Confusion Matrix:** TN=`56,644`, FP=`7`, FN=`21`, TP=`74`

### LightGBM (CV PR-AUC: `0.226240`)
- **Selected Hyperparameters:** `{"n_estimators": 300, "max_depth": 8, "num_leaves": 31, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8}`
- **Final Fit Duration:** `2.2414s` (CV Tuning: `13.32s`)
- **Confusion Matrix:** TN=`56,604`, FP=`47`, FN=`27`, TP=`68`

## 3. Winner Selection Rationale
- XGBoost achieved the highest ranking under Primary=PR-AUC (0.817132), Secondary=Precision (0.913580), Tertiary=Recall (0.778947), improving PR-AUC by +0.110533 over Version 2 (0.706599) and +0.145193 over Version 1.

## 4. Saved Production Artifacts
- **Model:** `D:\TrustTraceAI\TrustTraceAI\models\version_3\model.joblib`
- **Preprocessor:** `D:\TrustTraceAI\TrustTraceAI\models\version_3\preprocessor.joblib`
- **Metadata:** `D:\TrustTraceAI\TrustTraceAI\models\version_3\metadata.json`
