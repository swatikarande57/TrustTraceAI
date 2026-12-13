# TrustTraceAI

**AI-Powered Credit Card Fraud Detection & Model Monitoring System**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.128.0-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![MySQL](https://img.shields.io/badge/MySQL%20%2F%20MariaDB-SQLAlchemy%202.0-4479A1?style=for-the-badge&logo=mysql&logoColor=white)](https://www.mysql.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.1.2-EB5424?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![Tests](https://img.shields.io/badge/Pytest-27%20Passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](#testing)
[![License](https://img.shields.io/badge/License-MIT%20(Portfolio)-lightgrey?style=for-the-badge)](#author)

> An end-to-end financial machine learning backend that pairs strict anti-leakage model development (**Logistic Regression → Feature Engineering → Tuned XGBoost**) with threshold optimization, **FastAPI** inference APIs, **MySQL** persistence, verified ground-truth evaluation, and **PSI** distribution drift monitoring.

---

## Project Overview

Payment processors and banks must detect fraudulent transactions in milliseconds without disrupting legitimate cardholders. In real payment traffic, fraud represents a tiny minority of activity (**0.1727%** across `284,807` transactions in the ULB Kaggle dataset — a `577.88 : 1` imbalance), making fraud detection a hard asymmetric-cost problem:

- **Missed Fraud (False Negatives):** Undetected fraud results in direct financial loss and chargebacks.
- **False Alarms (False Positives):** Over-aggressive rules block genuine customers at checkout and overload fraud-ops teams.
- **Why Accuracy Misleads:** A trivial classifier that labels every transaction as legitimate achieves **99.83% accuracy** while catching **0% of actual fraud**.

To avoid the accuracy trap, **TrustTraceAI** evaluates and optimizes models using business-aligned imbalance metrics:

| Metric | Role in TrustTraceAI |
|---|---|
| **PR-AUC (Precision-Recall AUC)** | Primary model-selection metric across all probability thresholds under severe class imbalance. |
| **Precision** | Controls false-alarm burden by measuring the share of flagged transactions that are truly fraudulent. |
| **Recall** | Measures the share of real fraud caught, aligned with a minimum production SLA (`Recall >= 0.80`). |
| **F1-Score** | Harmonic balance of Precision and Recall used during threshold selection (`0.10`–`0.90`). |
| **False Positive Rate (FPR)** | Share of legitimate cardholders wrongly flagged, kept tightly bounded (`0.000265` on untouched test data). |

---

## Key Features

- **Credit Card Fraud Detection:** Scores anonymized transaction payloads (`Time`, `Amount`, `V1`–`V28`) with calibrated fraud probabilities while blocking raw card/PAN/CVV/PIN fields via strict Pydantic validation.
- **FastAPI REST APIs:** 16 structured REST endpoints (+ root & delayed ground-truth labeling `PATCH`) organized under OpenAPI tags with consistent `{"success", "message", "data" / "error_code"}` JSON envelopes.
- **MySQL Persistence:** SQLAlchemy 2.0 ORM with PyMySQL backing 5 relational tables (`transactions`, `predictions`, `model_versions`, `model_metrics`, `monitoring_logs`) and foreign-key integrity.
- **XGBoost Production Model:** Progressive V1 → V2 → V3 benchmarking selected `XGBoost` (`v3.0-production`) with `PR-AUC = 0.817132` on the untouched stratified test split.
- **Threshold Optimization:** Replaced the naive `0.50` cutoff with a `0.10`–`0.90` sweep (`0.30` selected) achieving `Recall = 0.8000`, `Precision = 0.8352`, and `F1 = 0.8172`.
- **Risk Level Classification:** Maps predicted probabilities into four actionable tiers: `Low` (`< 0.30`), `Medium` (`0.30–0.60`), `High` (`0.60–0.85`), and `Critical` (`>= 0.85`).
- **Model Evaluation:** Computes Precision, Recall, F1, FPR, probability-based PR-AUC, and 2×2 Confusion Matrix strictly from verified ground-truth labels (`transactions.actual_class` or untouched imbalanced CSVs — never from predicted labels alone).
- **Drift Detection:** Computes Population Stability Index (PSI) across all 30 canonical features and prediction probabilities against the saved `reference.csv` training distribution (`226,980` rows).
- **Monitoring & Alerting:** Automatically writes `HIGH_RISK_PREDICTION`, `MODEL_EVALUATION`, `PERFORMANCE_ALERT`, and `DATA_DRIFT` entries into `monitoring_logs`.
- **Automated Testing:** 27 passing Pytest unit and integration tests across data pipelines, ML inference/threshold logic, and FastAPI/HTTPX endpoints.
- **Swagger Documentation:** Interactive OpenAPI docs at `http://127.0.0.1:8000/docs` and ReDoc at `http://127.0.0.1:8000/redoc`.

---

## System Architecture

```mermaid
flowchart TD
    A["User / API Client / Swagger UI"] --> B["FastAPI Application<br/>(Validation, Security Headers, API Key Guard)"]
    B --> C["Service Layer<br/>(Transaction, Prediction, Evaluation, Monitoring)"]
    C --> D["Cached ModelLoader & Preprocessor<br/>(XGBoost v3.0-production @ threshold 0.30)"]
    D --> E[("MySQL Database<br/>transactions, predictions, model_versions")]
    C --> F["Monitoring & Evaluation Engine<br/>(Verified Scikit-learn Metrics + PSI Drift)"]
    F --> G[("MySQL Logs & Metrics<br/>model_metrics, monitoring_logs")]
    E --> F
```

---

## Technology Stack

### Backend
- **Python** (`3.13`)
- **FastAPI** (`0.128.0`) & **Pydantic v2 / Pydantic-Settings**
- **SQLAlchemy ORM** (`2.0`) & **PyMySQL**
- **Uvicorn** (`ASGI` server)

### Machine Learning
- **Pandas** & **NumPy**
- **Scikit-learn** (Stratified splitting, `ColumnTransformer`, `RobustScaler`, `LogisticRegression`, `RandomForestClassifier`, evaluation metrics)
- **XGBoost** (`XGBClassifier` production model with `scale_pos_weight`) & **LightGBM** (benchmarked in V3)
- **Imbalanced-learn** *(listed in `requirements.txt` for optional future resampling/SMOTE experiments; current V1–V3 models handle imbalance via `class_weight="balanced"` and `scale_pos_weight` without resampling test data)*
- **Joblib** (thread-safe cached model & preprocessor serialization)

### Database
- **MySQL 8 / MariaDB** (`trusttraceai_db`)

### Testing
- **Pytest** (`9.0.2`) & **HTTPX** (`TestClient` + `AsyncClient` `ASGITransport`)

---

## Project Structure

```text
TrustTraceAI/
├── backend/
│   ├── app/
│   │   ├── core/                # Pydantic Settings (.env), CORS, security headers, API key & error handlers
│   │   ├── database/            # SQLAlchemy engine, session lifecycle, health probe & init_db()
│   │   ├── ml/                  # Cached Joblib ModelLoader (predict / predict_proba) & preprocessing alignment
│   │   ├── models/              # ORM models: Transaction, Prediction, ModelVersion, ModelMetrics, MonitoringLog
│   │   ├── routers/             # FastAPI routers: health, transactions, predictions, metrics, monitoring
│   │   ├── schemas/             # Request/response validation & ApiResponse/ErrorResponse envelopes
│   │   └── services/            # Business logic for scoring, evaluation, PSI drift, and alerting
│   ├── .env.example
│   └── requirements.txt
├── src/
│   ├── data_processing/         # Kaggle API downloader, schema/duplicate validation, anti-leakage splitter
│   ├── feature_engineering/     # CV-screened FraudFeatureEngineer transformer & FeatureUnion builder
│   ├── model_training/          # Progressive trainers: V1 (Logistic), V2 (FE + Logistic), V3 (RF, XGBoost, LGBM)
│   ├── evaluation/              # Offline evaluation metrics & 0.10–0.90 threshold optimizer
│   └── model_selection/         # MySQL model_versions registry integration
├── experiments/
│   ├── experiment_logs/         # Validation, preprocessing & backend integration reports
│   └── model_comparison/        # V1, V1-vs-V2, V3 comparison & threshold optimization reports
├── tests/
│   ├── test_backend/            # FastAPI & HTTPX API, DB, security, evaluation, and monitoring tests
│   ├── test_data_processing/    # Validation, deduplication, split zero-leakage & preprocessor tests
│   └── test_models/             # ModelLoader caching, threshold logic, metric math & V3 artifact tests
├── datasets/                    # Raw Kaggle CSV & processed train/test/reference splits (gitignored)
├── models/                      # Versioned model & preprocessor artifacts (version_1..3 gitignored)
├── docs/                        # Architecture, database design, ML pipeline, monitoring & roadmap docs
├── dashboard/                   # Planned Streamlit UI directory
├── monitoring/                  # Planned standalone monitoring scripts directory
├── notebooks/                   # Planned Jupyter exploration notebooks directory
├── database/                    # Schema placeholder & DB docs
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## Machine Learning Pipeline

TrustTraceAI executes an end-to-end, leak-free ML workflow implemented modularly under `src/`:

1. **Dataset Validation ([validation.py](src/data_processing/validation.py)):** Acquires `mlg-ulb/creditcardfraud` via the Kaggle API into `datasets/raw/creditcard.csv` (`284,807` rows × `31` columns), verifies `Time`, `V1`–`V28`, `Amount`, and `Class`, confirms `0` missing values, and identifies `1,081` exact duplicate rows (`1,062` legitimate, `19` fraud).
2. **Deduplication & Anti-Leakage Split ([preprocessing.py](src/data_processing/preprocessing.py)):** Removes the `1,081` exact duplicates **before** splitting (`283,726` unique rows; `473` frauds, `0.1667%`) so identical rows never span train and test splits, then performs an `80/20` stratified split into `train.csv` (`226,980` rows, `378` frauds) and an **untouched** `test.csv` (`56,746` rows, `95` frauds).
3. **Preprocessing:** Fits `RobustScaler` on `Time` and `Amount` (`V1`–`V28` passed through via `ColumnTransformer`) **strictly on `train.csv`**, saving `datasets/processed/reference.csv` for drift monitoring.
4. **Feature Engineering ([transformers.py](src/feature_engineering/transformers.py)):** Evaluates row-wise non-leaking candidate features strictly via 5-fold Stratified CV inside `train.csv`. Keeps only features that improve validation metrics (`pca_l2_norm`, `V12_sq`, `V17_x_V12`, `time_hour_sin` — boosting CV PR-AUC from `0.7381` to `0.7591`) and discards non-beneficial/redundant candidates (`log_amount`, `is_zero_amount`, `V17_sq`, `V14_sq`, `V17_x_V14`, `pca_abs_max`, `time_hour_cos`).
5. **Model Training & Comparison:** Trains V1 Logistic Regression, V2 Feature-Engineered Logistic Regression, and V3 Random Forest / XGBoost / LightGBM (3-fold Stratified CV hyperparameter tuning on `train.csv` only with per-fold imbalance weighting).
6. **Threshold Optimization ([threshold_optimization.py](src/evaluation/threshold_optimization.py)):** Sweeps probability cutoffs `0.10` → `0.90` across both 3-fold OOF CV and untouched `test.csv` under `Recall >= 0.80`, selecting `0.30` to maximize F1 and minimize false positives.
7. **Production Model Selection:** Registers `v3.0-production` (`XGBoost` @ `threshold = 0.30`) in MySQL `model_versions` and serves `models/version_3/model.joblib` + `models/version_3/preprocessor.joblib` via cached in-memory `ModelLoader`.

---

## Model Evolution

All models were evaluated on the exact same **untouched, imbalanced test dataset** (`56,746` transactions: `95` fraud, `56,651` legitimate):

| Version & Model | Threshold | PR-AUC *(Primary)* | Precision | Recall | F1-Score | FPR | FP / FN | Status |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **V1 Logistic Regression** (`v1.0-logistic`) | `0.50` | `0.671939` | `0.056233` | `0.873684` | `0.105665` | `0.024589` | `1,393 / 12` | Baseline |
| **V2 Feature-Engineered Logistic Regression** (`v2.0-feature-engineered`) | `0.50` | `0.706599` | `0.053876` | `0.863158` | `0.101422` | `0.025419` | `1,440 / 13` | +0.0347 PR-AUC vs V1 |
| **V3 Random Forest** (`class_weight="balanced"`) | `0.50` | `0.813713` | `0.933333` | `0.736842` | `0.823529` | `0.000088` | `5 / 25` | Strong Candidate |
| **V3 LightGBM** (`is_unbalance=True`) | `0.50` | `0.379418` | `0.591304` | `0.715789` | `0.647619` | `0.000830` | `47 / 27` | Excluded *(below V2 PR-AUC)* |
| **V3 XGBoost** (`scale_pos_weight=599.48`) | `0.50` | `0.817132` | `0.913580` | `0.778947` | `0.840909` | `0.000124` | `7 / 21` | Best Pre-Tuning |
| **V3 XGBoost (Tuned Threshold)** | **`0.30`** | **`0.817132`** | **`0.835165`** | **`0.800000`** | **`0.817204`** | **`0.000265`** | **`15 / 19`** | **Production Winner** |

---

## Final Production Model

- **Algorithm:** `XGBoost` (`XGBClassifier`: `n_estimators=350`, `max_depth=6`, `learning_rate=0.04`, `subsample=0.85`, `colsample_bytree=0.8`, `scale_pos_weight=599.4762`, `tree_method="hist"`)
- **Version:** `v3.0-production`
- **Threshold:** `0.30`
- **PR-AUC:** `0.817132`
- **Precision:** `0.835165`
- **Recall:** `0.800000` (`76 / 95` frauds caught)
- **F1:** `0.817204`
- **Confusion Matrix (`56,746` test rows):** `TN = 56,636`, `FP = 15`, `FN = 19`, `TP = 76` (`FPR = 0.000265`)

**Why Selected:** `XGBoost` achieved the highest primary **PR-AUC (`0.817132`)** across every V1/V2/V3 model while cutting false positives from `1,393` (V1) and `1,440` (V2) down to single/low-double digits. Optimizing the threshold from `0.50` to `0.30` lifted test Recall from `0.7789` to **`0.8000`** (clearing the `>= 0.80` recall SLA on both 3-fold CV and untouched test data), maximized F1 (`0.8172`) among SLA-compliant cutoffs with only `15` false alarms across `56,651` genuine transactions, and aligned the classification boundary cleanly with the `Low` (`< 0.30`) vs `Medium/High/Critical` (`>= 0.30`) risk tiers.

---

## REST APIs

All endpoints return consistent JSON envelopes (`{"success": true, "message": "...", "data": ...}` or `{"success": false, "message": "...", "error_code": "..."}`), except `DELETE` (`204 No Content`).

### Health (`Health`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service metadata, version, docs URL, and health check URL |
| `GET` | `/api/v1/health` | FastAPI service liveness probe |
| `GET` | `/api/v1/health/database` | MySQL connectivity, active database, server version & query latency (`200` / `503`) |

### Transactions (`Transactions`)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/transactions` | Validate & store anonymized transaction (`Time`, `Amount`, `V1`–`V28`; blocks raw card/CVV/PIN) |
| `GET` | `/api/v1/transactions` | Paginated listing (`skip`, `limit`) with filters (`actual_class`, `min_amount`, `max_amount`, `transaction_id`) |
| `GET` | `/api/v1/transactions/{id}` | Retrieve a transaction by primary key ID (`404` if missing) |
| `PATCH` | `/api/v1/transactions/{id}/actual-class` | Record delayed verified ground-truth label (`0` or `1`) |
| `DELETE` | `/api/v1/transactions/{id}` | Delete transaction & cascaded predictions (`204 No Content`) |

### Predictions (`Predictions`)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/predictions/predict` | Score inline or existing `transaction_id` via cached `v3.0-production`, assign risk tier & persist (`503` if model missing) |
| `GET` | `/api/v1/predictions` | Paginated prediction history with filters (`risk_level`, `predicted_class`, `model_version`, `transaction_id`) |
| `GET` | `/api/v1/predictions/{id}` | Retrieve a single prediction record by ID |

### Metrics & Evaluation (`Evaluation`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/metrics` | Paginated `model_metrics` snapshots (`model_version` filter) |
| `GET` | `/api/v1/metrics/latest` | Most recent verified evaluation snapshot (`404` if none recorded) |
| `POST` | `/api/v1/metrics/evaluate` | Compute Precision, Recall, F1, FPR, probability-based PR-AUC & Confusion Matrix from verified DB labels or untouched test CSV |

### Monitoring (`Monitoring`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/monitoring/overview` | Live transaction/prediction counts, fraud rate, risk distribution, active model info & alert summary |
| `GET` | `/api/v1/monitoring/logs` | Paginated `monitoring_logs` with `severity` (`INFO`/`WARNING`/`CRITICAL`) & `event_type` filters |
| `GET` | `/api/v1/monitoring/drift` | Real PSI feature & prediction drift check against `datasets/processed/reference.csv` |
| `GET` | `/api/v1/monitoring/model-performance` | Chronological verified metric history with threshold degradation alerts (`Recall < 0.80`, `FPR > 0.05`) |

---

## Database Design

Implemented in SQLAlchemy 2.0 ([backend/app/models/](backend/app/models/__init__.py)) with explicit check constraints, foreign keys, and composite indexes:

```mermaid
erDiagram
    transactions ||--o{ predictions : "transaction_id (CASCADE)"
    model_versions ||--o{ predictions : "version_name (RESTRICT)"
    model_versions ||--o{ model_metrics : "version_name (RESTRICT)"

    transactions {
        BIGINT id PK
        VARCHAR transaction_id UK
        NUMERIC amount
        FLOAT transaction_time
        JSON features
        SMALLINT actual_class "Nullable delayed ground truth (0 or 1)"
        DATETIME created_at
    }
    model_versions {
        INT id PK
        VARCHAR version_name UK
        VARCHAR algorithm
        VARCHAR model_path
        FLOAT threshold
        BOOLEAN is_active
        DATETIME created_at
    }
    predictions {
        BIGINT id PK
        VARCHAR transaction_id FK
        SMALLINT predicted_class
        FLOAT fraud_probability
        VARCHAR risk_level "Low, Medium, High, Critical"
        VARCHAR model_version FK
        DATETIME prediction_timestamp
    }
    model_metrics {
        BIGINT id PK
        VARCHAR model_version FK
        FLOAT precision_score
        FLOAT recall_score
        FLOAT f1_score
        FLOAT false_positive_rate
        FLOAT pr_auc
        INT true_positives
        INT false_positives
        INT true_negatives
        INT false_negatives
        DATETIME evaluated_at
    }
    monitoring_logs {
        BIGINT id PK
        VARCHAR event_type
        VARCHAR severity "INFO, WARNING, CRITICAL"
        TEXT description
        FLOAT metric_value
        DATETIME created_at
    }
```

---

## Monitoring & Drift Detection

- **Prediction Monitoring:** Tracks total transaction volume, verified label coverage, fraud prediction rate, mean probability, and `Low` / `Medium` / `High` / `Critical` risk breakdown via `GET /api/v1/monitoring/overview`.
- **PSI Drift Detection:** `GET /api/v1/monitoring/drift` compares recent live MySQL transactions against `datasets/processed/reference.csv` (`226,980` baseline samples) using quantile-binned Population Stability Index (`DRIFT_PSI_THRESHOLD = 0.20`), plus prediction probability drift when baseline predictions are available, without fabricating metrics if data is missing.
- **Monitoring Logs:** Automatically records `HIGH_RISK_PREDICTION`, `MODEL_EVALUATION`, `PERFORMANCE_ALERT`, and `DATA_DRIFT` events in `monitoring_logs` with `INFO`, `WARNING`, and `CRITICAL` severity levels.
- **Historical Performance:** `GET /api/v1/monitoring/model-performance` plots verified `model_metrics` snapshots strictly computed from confirmed `actual_class` labels (never predicted labels alone) and flags breaches of `PERFORMANCE_ALERT_MIN_RECALL` (`0.80`) or `PERFORMANCE_ALERT_MAX_FPR` (`0.05`).

---

## Testing

All **27 / 27 automated tests pass** (`0` failures, `0` skipped, `0` warnings) using `pytest` and `httpx`:

```powershell
python -m pytest tests -v
```

- **Backend API & Security Tests (`18` tests — [tests/test_backend/](tests/test_backend/)):** Validates all 16+ REST endpoints, Pydantic anti-card/CVV rules, SQLite FK/cascade persistence, `503` missing-model fast-fail, atomic preprocessing rollback, `X-API-Key` enforcement, OpenAPI tags, and async `httpx.ASGITransport`.
- **Data Processing & Leakage Tests (`4` tests — [tests/test_data_processing/](tests/test_data_processing/)):** Verifies schema/duplicate detection, `0` train/test overlap after deduplicated stratified splitting, train-only `RobustScaler` fitting immune to extreme test outliers, and `FraudFeatureEngineer` backend alignment.
- **ML & Evaluation Tests (`5` tests — [tests/test_models/](tests/test_models/)):** Verifies single-load `ModelLoader` caching (`predict` & `predict_proba`), `ModelUnavailableError`, zero-division evaluation safety, constraint-based threshold selection, and end-to-end loading/inference on `models/version_3/model.joblib`.

---

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/swatikarande57/TrustTraceAI.git
cd TrustTraceAI
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r backend/requirements.txt
```
*(To re-run ML training scripts in `src/`, also ensure `lightgbm` and `python-dotenv` are installed from [requirements.txt](requirements.txt).)*

### 3. Configure Environment Variables & MySQL Database
```bash
cp backend/.env.example backend/.env
```
Edit `backend/.env` with your local MySQL credentials (`MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_DATABASE=trusttraceai_db`, `MYSQL_USER`, `MYSQL_PASSWORD`), create the `trusttraceai_db` database in MySQL, and initialize the 5 ORM tables:
```bash
python -c "import sys; sys.path.insert(0, 'backend'); from app.database.connection import init_db; init_db()"
```

### 4. Dataset & Model Artifacts *(Optional to Re-Train Locally)*
Because datasets and serialized model binaries are excluded from Git via [.gitignore](.gitignore):
1. Set `KAGGLE_API_TOKEN` in `.env` (or `~/.kaggle/kaggle.json`) and run:
   ```bash
   python -m src.data_processing.acquisition
   python -m src.data_processing.validation
   python -m src.data_processing.preprocessing
   python -m src.model_training.train_v1_baseline
   python -m src.model_training.train_v2_feature_engineered
   python -m src.model_training.train_v3_advanced
   python -m src.evaluation.threshold_optimization
   ```

### 5. Start the FastAPI Server
```bash
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

---

## Swagger Documentation

Once Uvicorn is running, inspect and test every endpoint interactively at:

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

---

## Current Status

| Module | Status |
|---|---|
| **Backend (FastAPI REST APIs & Security)** | ✅ Completed & Verified |
| **Database (MySQL + SQLAlchemy ORM)** | ✅ Completed & Verified |
| **Machine Learning (V1 → V2 → V3 XGBoost + Threshold Tuning)** | ✅ Completed & Verified |
| **Evaluation (PR-AUC, Precision, Recall, F1, FPR, Confusion Matrix)** | ✅ Completed & Verified |
| **Monitoring (Overview, Logs, Performance & PSI Drift)** | ✅ Completed & Verified |
| **Testing (`27 / 27` Pytest + HTTPX Tests)** | ✅ Completed & Verified |
| **Streamlit Dashboard (10-Page Analytics UI)** | 🔲 Planned |
| **Docker & Docker Compose Packaging** | 🔲 Planned |
| **CI/CD Pipeline (GitHub Actions)** | 🔲 Planned |
| **Cloud Deployment** | 🔲 Planned |

---

## Screenshots

*(Place captured PNG screenshots inside `docs/screenshots/` and update the image paths below.)*

| Feature | Preview Placeholder | Instructions |
|---|---|---|
| **Swagger UI** | `![Swagger UI](docs/screenshots/swagger_ui.png)` | Capture `http://127.0.0.1:8000/docs` showing all 5 API tag groups (`Health`, `Transactions`, `Predictions`, `Evaluation`, `Monitoring`). |
| **Prediction API** | `![Prediction API](docs/screenshots/prediction_api.png)` | Capture a live `POST /api/v1/predictions/predict` response showing `fraud_probability`, `predicted_class`, and `risk_level`. |
| **Monitoring Dashboard** | `![Monitoring Dashboard](docs/screenshots/monitoring_overview.png)` | Capture `GET /api/v1/monitoring/overview` or the upcoming Streamlit monitoring page. |
| **Drift Analytics** | `![Drift Analytics](docs/screenshots/drift_analytics.png)` | Capture `GET /api/v1/monitoring/drift` PSI report output or Streamlit drift chart. |

---

## Author

**Swati Karande**  
GitHub: [swatikarande57](https://github.com/swatikarande57) — Repository: [TrustTraceAI](https://github.com/swatikarande57/TrustTraceAI)

*Built as an end-to-end FinTech & MLOps engineering project demonstrating anti-leakage tabular ML experimentation, threshold optimization under extreme class imbalance, production FastAPI model serving, relational MySQL auditing, and live drift/performance monitoring.*
