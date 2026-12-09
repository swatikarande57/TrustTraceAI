# Continuous Model Monitoring Strategy — TrustTrace AI

## 1. Why Model Monitoring Matters

Deploying a fraud model is **not** the finish line—it is the starting line. Over time:
- Fraudsters change their behavior to evade detection (**concept drift**).
- Customer spending habits shift during holidays, inflation, or new payment channels (**data drift**).
- Software or upstream pipeline bugs can subtly corrupt incoming features.

TrustTrace AI includes a dedicated `monitoring/` subsystem built around **Evidently**, **Scikit-learn**, and **MySQL** across three pillars.

---

## 2. Three Pillars of Monitoring

### A. Transaction Monitoring (`monitoring/performance_tracking/` & `monitoring_logs`)
Tracks operational health and traffic behavior in near-real time:
- **Total transaction volume** over time windows (hourly/daily).
- **Fraud prediction count** vs. **Legitimate prediction count**.
- **Fraud probability distribution** (e.g., mean, median, quantiles of `fraud_probability`).
- **Risk tier distribution** (`Low Risk`, `Medium Risk`, `High Risk` percentages).
- **API response time (`inference_time_ms`)** to catch latency spikes before they slow down checkout.

### B. Model Performance Monitoring (`monitoring/performance_tracking/` & `model_metrics`)
Tracks true predictive quality over time using **Scikit-learn**:
- **Precision**
- **Recall**
- **F1-score**
- **False Positive Rate (FPR)**
- **PR-AUC**
- **Performance degradation alerts** (when live Recall drops below threshold or FPR exceeds acceptable limits).

> [!CAUTION]
> **Critical Rule: Never Calculate Performance Metrics From Predicted Labels Alone!**
> In production, a model predicts `0` or `1` immediately, while confirmed truth (`actual_labels`) arrives later from bank investigations or customer chargebacks. Computing Precision or Recall without `actual_labels` would compare the model to itself (always 100%, completely meaningless). Performance metrics are **only** calculated by joining `predictions` with verified rows in `actual_labels`.

### C. Data Drift Monitoring (`monitoring/drift_detection/` & `monitoring_logs`)
Uses **Evidently** to detect statistical shifts even **before** `actual_labels` arrive:
- **Feature distribution changes (Data Drift):** Compares incoming `Time`, `Amount`, and `V1`–`V28` distributions against the reference training distribution.
- **Prediction distribution changes (Prediction Drift):** Detects sudden spikes or drops in predicted fraud rates or average `fraud_probability`.
- **Drift Alerts (`monitoring/alerts/`):** Logs `WARNING` or `CRITICAL` records to `monitoring_logs` and surfaces them in the Streamlit **Data Drift Monitoring** page so ML engineers know when to investigate or retrain.

---

## 3. Monitoring Data Flow

1. **Live Inference:** FastAPI logs transactions (`transactions`) and scores + latencies (`predictions`).
2. **Scheduled / Triggered Traffic & Drift Check:**
   - Pulls recent `transactions` and `predictions` from MySQL.
   - Runs **Evidently** drift tests against the saved reference dataset in `datasets/processed/`.
   - Saves volume, latency, and drift results into `monitoring_logs`.
3. **Delayed Ground-Truth Evaluation:**
   - Analysts or external feeds record confirmed outcomes in `actual_labels`.
   - Performance tracker joins `predictions` + `actual_labels`, runs **Scikit-learn** metrics, and writes snapshots to `model_metrics`.
   - If metrics fall below configured thresholds (e.g., `PERFORMANCE_ALERT_MIN_RECALL`, `PERFORMANCE_ALERT_MAX_FPR`), an alert entry is logged.
4. **Dashboard Visibility:** Streamlit displays trends, drift charts, and alert statuses across dedicated monitoring pages.
