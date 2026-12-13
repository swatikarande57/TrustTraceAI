# TrustTraceAI — Dataset Validation Report (Phase 2)

- **Generated At (UTC):** `2026-12-13T08:00:37.973466+00:00`
- **Dataset File:** `D:\TrustTraceAI\TrustTraceAI\datasets\raw\creditcard.csv`
- **Schema & Integrity Status:** `PASSED`

## 1. Shape & Required Columns
- **Rows:** `284,807`
- **Columns:** `31`
- **`Time` present:** `True`
- **`Amount` present:** `True`
- **`V1`–`V28` present:** `True`
- **`Class` present:** `True`
- **Unexpected columns:** `[]`

## 2. Class Distribution & Imbalance
- **Legitimate (`Class = 0`):** `284,315` (`99.8273%`)
- **Fraudulent (`Class = 1`):** `492` (`0.1727%`)
- **Imbalance Ratio (Legit : Fraud):** `577.876 : 1`

## 3. Data Quality Checks
- **Total Missing Values:** `0`
- **Duplicate Rows:** `1,081` (`0.3796%` — 1062 legit, 19 fraud)
- **Time Range:** `0.0` to `172792.0` seconds
- **Amount Range:** `0.0` to `25691.16` (mean `88.3496`, median `22.0`)

## 4. Column Data Types
| Column | Dtype | Missing |
|---|---|---|
| `Time` | `float64` | `0` |
| `V1` | `float64` | `0` |
| `V2` | `float64` | `0` |
| `V3` | `float64` | `0` |
| `V4` | `float64` | `0` |
| `V5` | `float64` | `0` |
| `V6` | `float64` | `0` |
| `V7` | `float64` | `0` |
| `V8` | `float64` | `0` |
| `V9` | `float64` | `0` |
| `V10` | `float64` | `0` |
| `V11` | `float64` | `0` |
| `V12` | `float64` | `0` |
| `V13` | `float64` | `0` |
| `V14` | `float64` | `0` |
| `V15` | `float64` | `0` |
| `V16` | `float64` | `0` |
| `V17` | `float64` | `0` |
| `V18` | `float64` | `0` |
| `V19` | `float64` | `0` |
| `V20` | `float64` | `0` |
| `V21` | `float64` | `0` |
| `V22` | `float64` | `0` |
| `V23` | `float64` | `0` |
| `V24` | `float64` | `0` |
| `V25` | `float64` | `0` |
| `V26` | `float64` | `0` |
| `V27` | `float64` | `0` |
| `V28` | `float64` | `0` |
| `Amount` | `float64` | `0` |
| `Class` | `int64` | `0` |

## 5. Issues & Notes Detected
- Detected 1081 duplicate rows (0.3796% — 1062 legitimate, 19 fraud); handle carefully during Phase 3 cleaning without leaking test rows.
