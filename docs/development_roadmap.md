# Development Roadmap & Module Dependencies — TrustTrace AI

This roadmap ensures we build TrustTrace AI **one verified milestone at a time**, starting from solid data foundations and progressing cleanly to API serving, monitoring, and the dashboard.

---

## 1. Module Dependency Map

```text
Stage 0: Architecture & Documentation (Current Stage)
   │
   ▼
Stage 1: Environment & Dataset Setup (datasets/raw/ + requirements.txt)
   │
   ▼
Stage 2: ML Version 1 – Beginner Baseline (notebooks/version_1_beginner/ + src/)
   │
   ▼
Stage 3: ML Version 2 – Feature Engineering (notebooks/version_2_intermediate/ + src/)
   │
   ▼
Stage 4: ML Version 3 – Advanced Smart Models & Serialization (models/version_3/ + experiments/)
   │
   ▼
Stage 5: MySQL Database Setup (database/schema.sql → live MySQL tables)
   │
   ▼
Stage 6: FastAPI Backend & Model Integration (backend/app/)
   │
   ▼
Stage 7: Continuous Model Monitoring (monitoring/ + Evidently + Scikit-learn)
   │
   ▼
Stage 8: Streamlit Interactive Dashboard (dashboard/ + Plotly)
   │
   ▼
Stage 9: Automated Testing & Future Enhancements (tests/, Docker, optional Kafka)
```

### Why This Order Matters
- You cannot build **Version 2** without **Version 1**'s clean train/test split and baseline metrics.
- You cannot serve a model in **FastAPI** until **Version 3** produces a serialized model artifact and verified preprocessing pipeline.
- **FastAPI** needs **MySQL** (`database/schema.sql`) ready to persist transactions, predictions, and alerts.
- **Monitoring** needs real rows in `transactions`, `predictions`, and `actual_labels` to measure drift and live metrics.
- **Streamlit** consumes data from FastAPI and MySQL, so it comes after the backend and monitoring layers are operational.

---

## 2. Detailed Milestone Plan

| Milestone | Scope | Exit Criteria |
| :--- | :--- | :--- |
| **Milestone 0 (Done Here)** | Architecture, folder tree, documentation, `.gitignore`, `.env.example`, `database/schema.sql` placeholder. | All folders and docs verified and approved by you. |
| **Milestone 1: Setup & Data Check** | Create Python virtual environment, install ML packages, manually download Kaggle dataset into `datasets/raw/`, verify checksum/shape (`284,807 × 31`). | Dataset loads cleanly without errors. |
| **Milestone 2: ML Version 1 (Beginner)** | EDA notebook, data cleaning, stratified split, scaling, random undersampling on train set only, Logistic Regression, baseline evaluation & unit tests for data splitting. | Baseline metrics recorded on untouched test set; zero leakage verified. |
| **Milestone 3: ML Version 2 (Intermediate)** | Feature engineering (`src/feature_engineering/`), correlation/importance analysis, error analysis, V1 vs. V2 comparison logs. | Measurable comparison documented in `experiments/`. |
| **Milestone 4: ML Version 3 (Advanced)** | Compare Logistic Regression, Random Forest, XGBoost, LightGBM; CV + hyperparameter tuning + threshold optimization; save winning pipeline & metadata in `models/version_3/`. | Final model selected with justified Precision/Recall/FPR/PR-AUC trade-off. |
| **Milestone 5: MySQL Database** | Convert `database/schema.sql` placeholder into executable DDL, create MySQL database & all 8 tables, seed initial `model_versions` & demo `users`. | All 8 tables and foreign keys verified in MySQL. |
| **Milestone 6: FastAPI Backend** | Implement Pydantic schemas, DB connection, model loader, `/health`, `/predict`, history/metrics endpoints, risk classification, and backend tests. | API predicts transactions, stores rows in MySQL, and passes `pytest`. |
| **Milestone 7: Monitoring Engine** | Implement transaction stats logger, Scikit-learn delayed-label evaluator, and Evidently drift detector. | `monitoring_logs` and `model_metrics` populate accurately. |
| **Milestone 8: Streamlit Dashboard** | Build the 10 planned Streamlit pages with Plotly charts connected to FastAPI/MySQL. | All 10 pages interactive and verified end-to-end. |
| **Milestone 9: Packaging & Future Scale** | Full `tests/` suite, optional Dockerization, and optional Apache Kafka streaming producer/consumer. | Portfolio-ready deployment & documentation. |

---

## 3. Recommended First Implementation Task (After Your Approval)

Once you approve this architecture and documentation, the **first hands-on implementation task** should be **Milestone 1 + Version 1 Data Understanding & Splitting**:
1. Set up your local Python virtual environment and install the core ML packages.
2. Manually download `creditcard.csv` from Kaggle into `datasets/raw/`.
3. Build the **Version 1 Data Loading, Understanding, Cleaning & Stratified Split** notebook/module—verifying that `284,807` rows, `492` frauds (~0.172%), and an untouched imbalanced test split are locked in before any modeling begins.
