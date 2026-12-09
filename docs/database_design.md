# MySQL Database Design — TrustTrace AI

## 1. Design Goals & Security Rules

MySQL serves as the central relational database for TrustTrace AI. It connects transactions, model predictions, model versions, delayed ground-truth labels, alerts, and monitoring records in a clean, auditable structure.

### Critical Payment & Privacy Rules
- **NO Sensitive Payment Data:** Never store full credit card numbers (PAN), CVVs, PINs, magnetic stripe data, or real banking credentials.
- **Anonymized / Synthetic Identifiers:** Transactions and users are tracked using synthetic IDs (e.g., `user_id`, `transaction_ref`) and the anonymized dataset features (`Time`, `Amount`, `V1`–`V28`).
- **Delayed Ground-Truth Support:** Real-world fraud confirmation often arrives days or weeks after a transaction occurs. Therefore, `predictions` and `actual_labels` live in separate tables. Performance metrics (`model_metrics`) are calculated **only** when verified `actual_labels` exist.

---

## 2. Entity Relationship Diagram (ERD)

```mermaid
erDiagram
    users ||--o{ transactions : "initiates"
    transactions ||--o{ predictions : "evaluated_by"
    model_versions ||--o{ predictions : "generates"
    transactions ||--o| actual_labels : "verified_later_as"
    predictions ||--o| fraud_alerts : "triggers"
    model_versions ||--o{ model_metrics : "measured_in"
    model_versions ||--o{ monitoring_logs : "monitored_by"

    users {
        INT user_id PK
        VARCHAR username
        VARCHAR email
        VARCHAR role
        TIMESTAMP created_at
    }

    transactions {
        BIGINT transaction_id PK
        VARCHAR transaction_ref UK
        INT user_id FK
        DOUBLE time_elapsed
        DECIMAL amount
        JSON pca_features
        TIMESTAMP created_at
    }

    model_versions {
        INT model_version_id PK
        VARCHAR version_tag UK
        VARCHAR model_name
        VARCHAR algorithm
        DECIMAL decision_threshold
        VARCHAR artifact_path
        BOOLEAN is_active
        TIMESTAMP created_at
    }

    predictions {
        BIGINT prediction_id PK
        BIGINT transaction_id FK
        INT model_version_id FK
        TINYINT predicted_class
        DECIMAL fraud_probability
        VARCHAR risk_level
        DECIMAL inference_time_ms
        TIMESTAMP predicted_at
    }

    actual_labels {
        BIGINT label_id PK
        BIGINT transaction_id FK
        TINYINT actual_class
        VARCHAR label_source
        INT verified_by FK
        TIMESTAMP verified_at
    }

    fraud_alerts {
        BIGINT alert_id PK
        BIGINT prediction_id FK
        BIGINT transaction_id FK
        VARCHAR risk_level
        VARCHAR alert_status
        INT assigned_to FK
        TEXT resolution_notes
        TIMESTAMP created_at
        TIMESTAMP updated_at
    }

    model_metrics {
        BIGINT metric_id PK
        INT model_version_id FK
        VARCHAR evaluation_scope
        INT sample_count
        DECIMAL precision_score
        DECIMAL recall_score
        DECIMAL f1_score
        DECIMAL false_positive_rate
        DECIMAL pr_auc
        INT tp_count
        INT fp_count
        INT tn_count
        INT fn_count
        TIMESTAMP evaluated_at
    }

    monitoring_logs {
        BIGINT log_id PK
        INT model_version_id FK
        VARCHAR monitor_type
        INT transaction_volume
        INT predicted_fraud_count
        DECIMAL avg_fraud_probability
        DECIMAL avg_latency_ms
        BOOLEAN drift_detected
        DECIMAL drift_score
        VARCHAR status
        JSON details
        TIMESTAMP logged_at
    }
```

---

## 3. Detailed Table Specifications (8 Planned Tables)

### 1. `users`
- **Purpose:** Stores system users (fraud analysts, ML engineers, administrators, or synthetic demo customer accounts) for dashboard access, alert assignment, and audit trails.
- **Primary Key:** `user_id`
- **Important Columns:** `user_id`, `username` (unique), `email` (unique), `role` (e.g., `analyst`, `engineer`, `admin`, `synthetic_customer`), `is_active`, `created_at`.
- **Relationships:** Referenced by `transactions.user_id`, `actual_labels.verified_by`, and `fraud_alerts.assigned_to`.

### 2. `transactions`
- **Purpose:** Stores incoming anonymized credit card transaction features submitted for fraud scoring.
- **Primary Key:** `transaction_id`
- **Foreign Keys:** `user_id` → `users(user_id)` (nullable for anonymous/batch scoring).
- **Important Columns:** `transaction_id`, `transaction_ref` (unique synthetic UUID/string), `user_id`, `time_elapsed` (`Time`), `amount` (`Amount`), `pca_features` (JSON or individual `v1`–`v28` columns; finalized during DB implementation), `created_at`.
- **Relationships:** One transaction can be scored by one or more `predictions`, and receives at most one verified entry in `actual_labels`.

### 3. `model_versions`
- **Purpose:** Acts as the model registry—tracking every trained ML model across Version 1, Version 2, and Version 3, including which model is currently active in production.
- **Primary Key:** `model_version_id`
- **Important Columns:** `model_version_id`, `version_tag` (e.g., `v1.0.0`, `v2.0.0`, `v3.1.0`), `model_name`, `algorithm` (e.g., `LogisticRegression`, `XGBoost`), `decision_threshold`, `artifact_path`, `is_active`, `created_at`.
- **Relationships:** Referenced by `predictions`, `model_metrics`, and `monitoring_logs`.

### 4. `predictions`
- **Purpose:** Records every fraud prediction made by the FastAPI service, including probability, risk tier, and latency.
- **Primary Key:** `prediction_id`
- **Foreign Keys:**
  - `transaction_id` → `transactions(transaction_id)`
  - `model_version_id` → `model_versions(model_version_id)`
- **Important Columns:** `prediction_id`, `transaction_id`, `model_version_id`, `predicted_class` (`0` or `1`), `fraud_probability`, `risk_level` (`Low Risk`, `Medium Risk`, `High Risk`), `inference_time_ms`, `predicted_at`.
- **Relationships:** High-risk predictions trigger entries in `fraud_alerts`.

### 5. `actual_labels`
- **Purpose:** Stores confirmed ground-truth outcomes (`0` = confirmed legitimate, `1` = confirmed fraud) once real-world verification (e.g., customer confirmation or chargeback investigation) is completed.
- **Primary Key:** `label_id`
- **Foreign Keys:**
  - `transaction_id` → `transactions(transaction_id)` (unique per transaction)
  - `verified_by` → `users(user_id)`
- **Important Columns:** `label_id`, `transaction_id`, `actual_class` (`0` or `1`), `label_source` (e.g., `chargeback`, `analyst_review`, `customer_confirmed`), `verified_by`, `verified_at`.
- **Why Separate From `predictions`?** Ground truth arrives asynchronously. Separating `actual_labels` guarantees we never confuse predicted labels with actual truth when calculating model performance.

### 6. `fraud_alerts`
- **Purpose:** Tracks suspicious (`High Risk` / flagged) transactions that require investigation by a fraud analyst.
- **Primary Key:** `alert_id`
- **Foreign Keys:**
  - `prediction_id` → `predictions(prediction_id)`
  - `transaction_id` → `transactions(transaction_id)`
  - `assigned_to` → `users(user_id)`
- **Important Columns:** `alert_id`, `prediction_id`, `transaction_id`, `risk_level`, `alert_status` (`OPEN`, `INVESTIGATING`, `CONFIRMED_FRAUD`, `FALSE_ALARM`), `assigned_to`, `resolution_notes`, `created_at`, `updated_at`.

### 7. `model_metrics`
- **Purpose:** Stores offline evaluation snapshots (from test sets) and live production performance snapshots (calculated **only** by joining `predictions` with verified `actual_labels`).
- **Primary Key:** `metric_id`
- **Foreign Keys:** `model_version_id` → `model_versions(model_version_id)`
- **Important Columns:** `metric_id`, `model_version_id`, `evaluation_scope` (`offline_test`, `live_verified_window`), `sample_count`, `precision_score`, `recall_score`, `f1_score`, `false_positive_rate`, `pr_auc`, `tp_count`, `fp_count`, `tn_count`, `fn_count`, `evaluated_at`.

### 8. `monitoring_logs`
- **Purpose:** Logs periodic operational and statistical health checks—covering transaction volume, risk distribution, API response time, and Evidently data/prediction drift alerts.
- **Primary Key:** `log_id`
- **Foreign Keys:** `model_version_id` → `model_versions(model_version_id)`
- **Important Columns:** `log_id`, `model_version_id`, `monitor_type` (`TRANSACTION_STATS`, `DATA_DRIFT`, `PERFORMANCE_ALERT`), `transaction_volume`, `predicted_fraud_count`, `avg_fraud_probability`, `avg_latency_ms`, `drift_detected`, `drift_score`, `status` (`OK`, `WARNING`, `CRITICAL`), `details` (JSON summary), `logged_at`.

---

## 4. How Data Moves Between Tables

1. **Registration:** An active model is registered in `model_versions`. An analyst or synthetic user exists in `users`.
2. **Scoring Request:** A new payment arrives → inserted into `transactions` → scored by the active model → result saved in `predictions`.
3. **Alerting:** If `predictions.risk_level == 'High Risk'`, a new row is inserted into `fraud_alerts` with status `OPEN`.
4. **Investigation & Ground Truth:** An analyst reviews the alert in Streamlit, updates `fraud_alerts.alert_status`, and records the confirmed outcome in `actual_labels`.
5. **Monitoring & Metrics:**
   - The drift/traffic monitor reads `transactions` and `predictions`, runs Evidently comparisons, and writes summary rows to `monitoring_logs`.
   - The performance monitor joins `predictions` + `actual_labels` for verified transactions only, computes Precision/Recall/F1/FPR/PR-AUC via Scikit-learn, and inserts a new snapshot into `model_metrics`.
