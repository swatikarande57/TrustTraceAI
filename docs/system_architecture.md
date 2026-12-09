# System Architecture — TrustTrace AI

## 1. High-Level Architecture Overview

TrustTrace AI is organized into five connected layers so each responsibility stays clean, testable, and beginner-friendly:

1. **Offline ML Experimentation & Training Layer (`notebooks/`, `src/`, `experiments/`, `models/`)**
   - Explores the dataset, engineers features, trains Version 1 → Version 2 → Version 3 models, compares results fairly on an untouched imbalanced test set, and saves versioned model artifacts.
2. **API & Inference Layer (`backend/`)**
   - Built with **FastAPI**. Loads the active serialized model, validates incoming transaction payloads, calculates fraud probability, assigns a risk tier (`Low Risk`, `Medium Risk`, `High Risk`), logs response time, and persists data to MySQL.
3. **Storage Layer (`database/` – MySQL)**
   - Stores anonymized transactions, model predictions, model version registry, verified delayed ground-truth labels, evaluation metrics, monitoring logs, and fraud alerts across 8 normalized tables.
4. **Continuous Monitoring Layer (`monitoring/`)**
   - Tracks transaction volume & risk distribution, evaluates real-world metrics with **Scikit-learn** once `actual_labels` arrive, and detects input/prediction distribution changes with **Evidently**.
5. **Visualization & Operations Layer (`dashboard/`)**
   - Built with **Streamlit** and **Plotly**. Provides 10 interactive pages for transaction management, live fraud checks, alert triage, model comparison, performance tracking, and drift monitoring.

*(Optional Future Layer: **Apache Kafka** can sit in front of the FastAPI inference service to stream high-volume transactions asynchronously once the core synchronous system is working and verified.)*

---

## 2. Transaction-to-Prediction-to-Monitoring Flowchart

```mermaid
flowchart TD
    A["Client / Dashboard / Future Kafka Stream<br/>(Anonymized Transaction Input)"] --> B["FastAPI Backend<br/>(Input Validation via Pydantic)"]
    B --> C["Model Integration Layer<br/>(Load Active Versioned Model & Preprocessing Pipeline)"]
    C --> D["Fraud Scoring Engine<br/>(Predict Class 0/1 & Fraud Probability)"]
    D --> E{"Risk Classification"}
    E -->|"Low Probability"| F1["Low Risk"]
    E -->|"Medium Probability"| F2["Medium Risk"]
    E -->|"High Probability"| F3["High Risk"]

    B -->|"Store Transaction"| G[("MySQL: transactions")]
    D -->|"Store Score & Latency"| H[("MySQL: predictions")]
    F3 -->|"Create Alert Record"| I[("MySQL: fraud_alerts")]

    J["Delayed Verification<br/>(Bank / Analyst Confirmation)"] --> K[("MySQL: actual_labels")]

    G --> L["Monitoring Engine<br/>(Evidently Drift + Volume Stats)"]
    H --> L
    K --> M["Performance Evaluator<br/>(Scikit-learn Metrics:<br/>Precision, Recall, F1, FPR, PR-AUC)"]
    H --> M

    L --> N[("MySQL: monitoring_logs")]
    M --> O[("MySQL: model_metrics")]

    G --> P["Streamlit Dashboard<br/>(10 Pages: Overview, Alerts,<br/>Evaluation, Drift, Versions)"]
    H --> P
    I --> P
    N --> P
    O --> P
```

---

## 3. Step-by-Step Transaction Workflow

1. **Transaction Submission:** A user or client submits an anonymized transaction payload (`Time`, `Amount`, `V1`–`V28`, anonymized `user_id` / `transaction_ref`) to the FastAPI backend.
2. **Validation:** FastAPI Pydantic schemas verify that all required numeric fields are present, properly typed, and within valid ranges (e.g., non-negative `Amount`).
3. **Persistence of Input:** The transaction is saved in the MySQL `transactions` table (never storing card numbers, CVVs, or PINs).
4. **Preprocessing & Prediction:** The backend's `model_integration` module passes the features through the exact preprocessing/feature pipeline associated with the active `model_versions` entry and computes:
   - `fraud_probability` (between `0.0` and `1.0`)
   - `predicted_class` (`0` or `1`, based on the model's optimized decision threshold)
   - `risk_level` (`Low Risk`, `Medium Risk`, or `High Risk`)
5. **Prediction & Alert Storage:**
   - The prediction, model version reference, and API response time are saved in `predictions`.
   - If the transaction crosses the High Risk threshold (or suspicious rule), a record is created in `fraud_alerts` with an initial status (e.g., `OPEN`) for analyst review.
6. **Delayed Ground-Truth Arrival:** Hours, days, or weeks later, confirmed fraud reports or chargebacks arrive and are recorded in `actual_labels` linked to the original transaction.
7. **Monitoring & Re-evaluation:**
   - **Transaction Monitoring** summarizes volume, fraud rate, risk breakdown, and API latency into `monitoring_logs`.
   - **Data Drift Monitoring (Evidently)** compares recent live transactions against the training reference distribution and logs drift alerts in `monitoring_logs`.
   - **Performance Monitoring (Scikit-learn)** joins `predictions` with `actual_labels` (never using predicted labels as ground truth!) to compute Precision, Recall, F1, FPR, and PR-AUC, storing snapshots in `model_metrics`.
8. **Dashboard Inspection:** Analysts and engineers open the **Streamlit** dashboard to review alerts, inspect prediction history, compare model versions, and check for drift or performance degradation.
