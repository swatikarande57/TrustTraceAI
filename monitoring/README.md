# Model Monitoring (`monitoring/`)

Dedicated subsystem for observing TrustTrace AI in production using **Evidently**, **Scikit-learn**, and **MySQL**.

*Status: Architecture documented. Monitoring scripts are NOT implemented yet.*

## Subfolders

- `performance_tracking/` — Tracks transaction volume, fraud/legitimate counts, probability & risk distributions, API latency, and computes Precision/Recall/F1/FPR/PR-AUC **strictly against verified `actual_labels`**.
- `drift_detection/` — Runs **Evidently** statistical comparisons between the saved training reference dataset (`datasets/processed/`) and recent live `transactions` / `predictions`.
- `alerts/` — Evaluates monitoring thresholds (drift detected, Recall drop, FPR spike) and writes structured status records to MySQL `monitoring_logs`.

See [docs/model_monitoring.md](../docs/model_monitoring.md) for the full monitoring rules and workflow.
