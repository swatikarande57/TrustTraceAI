# Streamlit Dashboard (`dashboard/`)

Interactive multi-page analytics and operations UI built with **Streamlit**, **Plotly**, and **Pandas**.

*Status: Architecture & page plan documented. Dashboard pages are NOT implemented yet.*

## Subfolders

- `pages/` — Holds individual Streamlit page modules corresponding to the 10 planned views below.

## Planned 10 Dashboard Pages

1. **Executive Overview** — High-level KPIs (total transactions, fraud vs. legitimate counts, alert backlog, active model health).
2. **Transaction Management** — Search and inspect anonymized transaction records.
3. **Fraud Detection** — Interactive single-transaction or batch scoring form calling the FastAPI backend to view probability and risk level (`Low`, `Medium`, `High`).
4. **Prediction History** — Historical log of predictions, probabilities, risk tiers, and inference latency.
5. **Model Evaluation** — Confusion Matrix, Precision, Recall, F1-score, FPR, PR-AUC, and Precision-Recall Curve for the active model.
6. **Model Comparison** — Side-by-side Plotly comparison across Version 1, Version 2, and Version 3 candidates (Logistic Regression, Random Forest, XGBoost, LightGBM).
7. **Performance Monitoring** — Time-series tracking of Precision, Recall, F1, FPR, and PR-AUC computed strictly from verified `actual_labels`.
8. **Data Drift Monitoring** — Evidently drift charts for feature distributions (`Time`, `Amount`, `V1`–`V28`) and prediction drift alerts.
9. **Fraud Alerts** — Analyst triage queue for `High Risk` transactions (`OPEN`, `INVESTIGATING`, `CONFIRMED_FRAUD`, `FALSE_ALARM`).
10. **Model Version Management** — Inspect registered `model_versions`, thresholds, and active deployment status.
