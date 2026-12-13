# TrustTraceAI — Preprocessing & Anti-Leakage Report (Phase 3)

- **Generated At (UTC):** `2026-12-13T08:38:43.960513+00:00`
- **Random State:** `42`
- **Test Split Ratio:** `0.2`

## 1. Duplicate Removal Summary
- **Original Dataset Size:** `284,807` rows
- **Exact Duplicates Removed:** `1,081` (`1,062` legitimate, `19` fraud)
- **Size After Duplicate Removal:** `283,726` rows (`283,253` legitimate, `473` fraud)

## 2. Stratified Train / Test Split (Untouched Test Set)
| Split | Rows | Legitimate (0) | Fraud (1) | Fraud % | Legitimate % |
|---|---|---|---|---|---|
| **Train** | `226,980` | `226,602` | `378` | `0.1665%` | `99.8335%` |
| **Test (Untouched)** | `56,746` | `56,651` | `95` | `0.1674%` | `99.8326%` |

## 3. Saved Artifacts
- **Train Split CSV:** `D:\TrustTraceAI\TrustTraceAI\datasets\processed\train.csv`
- **Test Split CSV (Untouched):** `D:\TrustTraceAI\TrustTraceAI\datasets\processed\test.csv`
- **Monitoring Reference CSV:** `D:\TrustTraceAI\TrustTraceAI\datasets\processed\reference.csv`
- **Preprocessing Pipeline Artifact (Train-Fitted Only):** `D:\TrustTraceAI\TrustTraceAI\models\preprocessing_pipeline.joblib`
