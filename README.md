# TrustTrace AI

**TrustTrace AI – An Intelligent Credit Card Fraud Detection and Continuous Model Monitoring System Using Machine Learning**

> **Current Stage:** Architecture, Folder Structure & Documentation Phase (Milestone 0). Application code, ML training scripts, API endpoints, database queries, and dashboard pages are intentionally not implemented yet.

---

## 1. Project Introduction

**TrustTrace AI** is an end-to-end Financial Technology (FinTech) and Machine Learning system built to analyze credit card transactions, predict fraudulent activity, assign actionable fraud risk scores, store transaction and prediction records in **MySQL**, and continuously monitor model performance and data drift over time.

Rather than treating fraud detection as a one-time notebook experiment, TrustTrace AI connects **progressive ML development (Versions 1 → 2 → 3)** with a **FastAPI inference backend**, **MySQL persistence**, **Evidently + Scikit-learn monitoring**, and an interactive **10-page Streamlit dashboard**.

---

## 2. Problem Statement

Credit card fraud is a high-impact financial security challenge with two competing risks:
- **Too lenient (False Negatives):** Fraudulent transactions slip through undetected, causing direct financial loss.
- **Too strict (False Positives):** Legitimate customers experience frustrating card declines ("false alarms") and overwhelm fraud analysts.

In real transaction data, fraud represents a tiny fraction (~0.172%) of all payments. Traditional rule-based checks miss evolving fraud patterns, while naive ML models that optimize **accuracy** can appear "99.83% accurate" simply by predicting every transaction as legitimate—catching zero fraud.

TrustTrace AI frames this as an **imbalanced binary classification** problem:
- `Class = 0`: **Legitimate transaction**
- `Class = 1`: **Fraudulent transaction**

---

## 3. Project Objectives

- Identify fraudulent transactions reliably under extreme class imbalance.
- Detect suspicious patterns across transaction features and compute calibrated fraud probabilities.
- Classify transactions into **Low Risk**, **Medium Risk**, and **High Risk** tiers to control false alarms.
- Maintain strict anti-leakage ML practices (split before resampling; untouched imbalanced test set).
- Persist anonymized transactions, predictions, model versions, alerts, and delayed verified labels in **MySQL**.
- Monitor transaction health, live model performance (only when verified ground truth exists), and feature/prediction drift.

---

## 4. Dataset Information

- **Dataset:** [Kaggle – Credit Card Fraud Detection (ULB Machine Learning Group)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Total Transactions:** `284,807`
- **Fraudulent Transactions (`Class = 1`):** `492` (~0.172%)
- **Legitimate Transactions (`Class = 0`):** `284,315` (~99.828%)
- **Features:**
  - `Time`: Seconds elapsed between each transaction and the first transaction in the dataset.
  - `V1` – `V28`: 28 anonymized numerical features produced via **Principal Component Analysis (PCA)**.
  - `Amount`: Transaction amount.
  - `Class`: Target label (`0` = Legitimate, `1` = Fraudulent).

> [!IMPORTANT]
> The dataset is **not** downloaded automatically and must not be committed to Git. Place `creditcard.csv` manually inside `datasets/raw/`. Never invent extra raw columns or store real card numbers, CVVs, or PINs.

---

## 5. Three Progressive ML Versions

| Version | Focus | Algorithms & Key Additions |
| :--- | :--- | :--- |
| **Version 1 – Beginner** | Basic Fraud Detection | Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, **Logistic Regression**, EDA, cleaning, stratified split, random undersampling (train only), Confusion Matrix, Precision, Recall, F1-score. |
| **Version 2 – Intermediate** | Feature Engineering | Derived features (from `Time`, `Amount`, `V1`–`V28`), feature selection, correlation analysis, feature importance, improved preprocessing, retraining, error analysis, and V1 vs. V2 comparison. |
| **Version 3 – Advanced** | Smart Fraud Detection | Compares **Logistic Regression, Random Forest, XGBoost, and LightGBM**; advanced imbalance handling, cross-validation, hyperparameter tuning, **threshold optimization**, FPR & PR-AUC evaluation, model selection, serialization, and versioning. |

---

## 6. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Data & ML** | Python, NumPy, Pandas, Scikit-learn, imbalanced-learn, XGBoost, LightGBM, Matplotlib, Seaborn, Joblib, Jupyter |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Database** | MySQL (8 relational tables) |
| **Monitoring** | Evidently (data & prediction drift), Scikit-learn (verified live metrics), MySQL (`monitoring_logs`, `model_metrics`) |
| **Dashboard** | Streamlit, Plotly, Pandas |
| **Testing & Tooling** | Pytest, HTTPX, Git & GitHub |
| **Future Scale (Optional)** | Apache Kafka (streaming), Docker (containerization) |

---

## 7. System Architecture

Transactions flow from client/dashboard inputs through FastAPI validation, active model inference, MySQL persistence, asynchronous ground-truth verification, and continuous monitoring before surfacing insights in Streamlit.

```mermaid
flowchart LR
    Input["Anonymized Transaction<br/>(Dashboard / API Client)"] --> API["FastAPI Backend<br/>(Validation + Model Scoring)"]
    API --> Risk["Risk Classification<br/>(Low / Medium / High)"]
    API --> DB[("MySQL Database<br/>8 Core Tables")]
    Truth["Delayed Verification<br/>(actual_labels)"] --> DB
    DB --> Monitor["Monitoring Layer<br/>(Evidently Drift +<br/>Scikit-learn Metrics)"]
    Monitor --> DB
    DB --> UI["Streamlit Dashboard<br/>(10 Pages + Plotly)"]
```

For the detailed end-to-end architecture flowchart and step-by-step lifecycle, see [docs/system_architecture.md](docs/system_architecture.md).

---

## 8. Folder Structure

```text
TrustTraceAI/
├── datasets/
│   ├── raw/                  # Manually downloaded Kaggle CSV (ignored by Git)
│   ├── processed/            # Cleaned splits & reference datasets (ignored by Git)
│   └── README.md
├── notebooks/
│   ├── version_1_beginner/
│   ├── version_2_intermediate/
│   ├── version_3_advanced/
│   └── README.md
├── src/
│   ├── data_processing/      # Loading, cleaning, stratified split, train-only resampling
│   ├── feature_engineering/  # Feature creation, correlation & selection
│   ├── model_training/       # Training scripts for V1, V2, V3 models
│   ├── evaluation/           # Metrics, PR-AUC, FPR, threshold tuning, error analysis
│   ├── model_selection/      # Cross-version comparison & serialization
│   ├── utils/                # Shared helpers & logging
│   └── README.md
├── models/
│   ├── version_1/            # Saved V1 artifacts
│   ├── version_2/            # Saved V2 artifacts
│   ├── version_3/            # Saved V3 candidate & selected production model
│   └── README.md
├── experiments/
│   ├── experiment_logs/      # Run parameters & CV logs
│   ├── model_comparison/     # Fair comparisons on untouched test set
│   └── README.md
├── backend/
│   ├── app/
│   │   ├── routes/           # FastAPI route handlers
│   │   ├── schemas/          # Pydantic request/response schemas
│   │   ├── services/         # Scoring, risk classification, alert logic
│   │   ├── database/         # MySQL connection & repository layer
│   │   ├── model_integration/# Model loading & inference latency tracking
│   │   ├── config/           # Environment & threshold settings
│   │   └── utils/            # Backend helpers
│   └── README.md
├── database/
│   ├── schema.sql            # MySQL 8-table schema placeholder
│   └── README.md
├── dashboard/
│   ├── pages/                # 10 planned Streamlit pages
│   └── README.md
├── monitoring/
│   ├── performance_tracking/ # Traffic stats & verified-label Scikit-learn metrics
│   ├── drift_detection/      # Evidently data & prediction drift checks
│   ├── alerts/               # Threshold alerting into monitoring_logs
│   └── README.md
├── tests/
│   ├── test_data_processing/ # Leakage & split verification tests
│   ├── test_models/          # Prediction & metric tests
│   ├── test_backend/         # API validation & health tests
│   └── README.md
├── docs/                     # Detailed architecture, DB, ML, monitoring & roadmap docs
├── requirements.txt          # Planned dependencies (placeholder)
├── .gitignore
├── .env.example
└── README.md
```

---

## 9. ML Pipeline

```text
Dataset → Data Understanding → Data Cleaning → EDA → Stratified Train-Test Split
   → Preprocessing (Fit on Train Only) → Feature Engineering → Train-Only Imbalance Handling
   → Model Training → Evaluation (Untouched Test Set) → Model Comparison
   → Final Model Selection & Threshold Optimization → Model Saving & Versioning
```

**Core Leakage Prevention Rules:**
1. Split the dataset **before** applying any undersampling or oversampling.
2. Apply resampling **only** to training data; keep the final test set untouched and imbalanced.
3. Evaluate every model and version on the **exact same untouched test set**.

See [docs/ml_pipeline.md](docs/ml_pipeline.md) for full details.

---

## 10. Evaluation Metrics and Their Importance

Because fraud is ~0.172% of all transactions, **accuracy is never used as a primary metric**. Instead, TrustTrace AI evaluates:
- **Confusion Matrix:** Exact breakdown of True Positives, False Positives, True Negatives, and False Negatives.
- **Precision:** Percentage of flagged transactions that are truly fraudulent (controls false alarms).
- **Recall:** Percentage of actual fraudulent transactions caught (controls missed fraud).
- **F1-Score:** Balanced harmonic mean of Precision and Recall.
- **False Positive Rate (FPR):** Share of legitimate transactions wrongly flagged as fraud (protects customer experience).
- **PR-AUC (Precision-Recall AUC):** Gold-standard summary metric across thresholds for severely imbalanced datasets.

---

## 11. MySQL Database Design

TrustTrace AI plans **8 relational tables** (placeholder in [database/schema.sql](database/schema.sql), full specification in [docs/database_design.md](docs/database_design.md)):
1. `users` — Analysts, engineers, admins, and synthetic demo users.
2. `transactions` — Anonymized transaction payloads (`Time`, `Amount`, `V1`–`V28`, synthetic `transaction_ref`).
3. `model_versions` — Registry of trained models, thresholds, and active status.
4. `predictions` — Fraud probability, predicted class, risk level, and inference latency.
5. `actual_labels` — Delayed verified ground truth (`0`/`1`) from chargebacks or analyst reviews.
6. `fraud_alerts` — High-risk alert queue and investigation status.
7. `model_metrics` — Offline and verified-live Precision, Recall, F1, FPR, and PR-AUC snapshots.
8. `monitoring_logs` — Traffic volume, latency, and Evidently drift alerts.

**Security Rule:** Never store full card numbers, CVVs, PINs, or payment credentials.

---

## 12. FastAPI Backend Architecture

Organized under `backend/app/` into `routes/`, `schemas/`, `services/`, `database/`, `model_integration/`, `config/`, and `utils/`. When implemented, it will support transaction input validation, model loading, fraud probability scoring, **Low / Medium / High Risk** classification, MySQL storage, prediction history, model metrics, monitoring info, and API health checks. See [backend/README.md](backend/README.md).

---

## 13. Streamlit Dashboard Architecture

Organized under `dashboard/pages/` using **Streamlit**, **Plotly**, and **Pandas** across 10 planned pages:
1. Executive Overview
2. Transaction Management
3. Fraud Detection
4. Prediction History
5. Model Evaluation
6. Model Comparison
7. Performance Monitoring
8. Data Drift Monitoring
9. Fraud Alerts
10. Model Version Management

See [dashboard/README.md](dashboard/README.md).

---

## 14. Monitoring Strategy

Monitoring covers three pillars under `monitoring/` (detailed in [docs/model_monitoring.md](docs/model_monitoring.md)):
- **Transaction Monitoring:** Volume, fraud vs. legitimate counts, probability & risk distributions, API response time.
- **Model Performance Monitoring:** Precision, Recall, F1, FPR, and PR-AUC via Scikit-learn — **computed strictly when verified `actual_labels` exist (never from predicted labels alone)**.
- **Data Drift Monitoring:** Feature and prediction distribution shifts detected via **Evidently** and logged to MySQL `monitoring_logs`.

---

## 15. Future Enhancements

Once the core ML → MySQL → FastAPI → Monitoring → Streamlit pipeline is verified:
- **Apache Kafka** integration for asynchronous high-throughput transaction streaming.
- **Docker** & Docker Compose for reproducible multi-service deployment.
- Automated CI/CD testing via GitHub Actions.

---

## 16. Installation Instructions (Placeholder)

> [!NOTE]
> Package installation and environment setup will take place in **Milestone 1** after architecture approval.

Planned local setup sequence:
```bash
# 1. Create and activate a Python virtual environment
python -m venv .venv

# 2. Install planned dependencies (Milestone 1)
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env

# 4. Download Kaggle dataset manually into datasets/raw/creditcard.csv
```

---

## 17. Current Development Status

- [x] **Milestone 0:** Project architecture, folder structure, MySQL schema placeholder, and comprehensive documentation (`docs/`).
- [ ] **Milestone 1:** Environment setup & manual Kaggle dataset verification.
- [ ] **Milestone 2:** ML Version 1 (Beginner Baseline).
- [ ] **Milestone 3:** ML Version 2 (Feature Engineering & Comparison).
- [ ] **Milestone 4:** ML Version 3 (Advanced Models, Tuning, Thresholds & Serialization).
- [ ] **Milestone 5:** MySQL Database creation (`database/schema.sql`).
- [ ] **Milestone 6:** FastAPI Backend implementation.
- [ ] **Milestone 7:** Continuous Monitoring (Evidently + Scikit-learn + MySQL).
- [ ] **Milestone 8:** 10-Page Streamlit Dashboard.
- [ ] **Milestone 9:** Full Testing & Optional Docker / Kafka integration.

See [docs/development_roadmap.md](docs/development_roadmap.md) for module dependencies and the recommended first implementation task.
