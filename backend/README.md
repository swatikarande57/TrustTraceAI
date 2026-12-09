# FastAPI Backend (`backend/`)

The backend exposes REST APIs built with **FastAPI** to serve the trained fraud detection model, validate incoming transactions, store records in MySQL, and provide monitoring/metrics data to the Streamlit dashboard.

*Status: Architecture & folder structure created. Endpoints are NOT implemented yet.*

## Folder Organization (`backend/app/`)

| Folder | Responsibility |
| :--- | :--- |
| `routes/` | API endpoint definitions (health check, transaction prediction, prediction history, model performance, monitoring status). |
| `schemas/` | Pydantic request/response models for strict input validation (ensuring valid `Time`, `Amount`, `V1`–`V28` and blocking raw card/CVV fields). |
| `services/` | Business logic connecting validation, model scoring, risk-tier assignment (`Low Risk`, `Medium Risk`, `High Risk`), and alert creation. |
| `database/` | MySQL connection pool, session management, and repository helpers. |
| `model_integration/` | Loads serialized versioned models and preprocessing pipelines from `models/`, runs inference, and measures latency (`inference_time_ms`). |
| `config/` | Application settings loaded safely from environment variables (`.env`), including risk thresholds and DB configuration. *(Added for clean separation of configuration as specified in backend requirements.)* |
| `utils/` | Shared helpers (logging, timestamp formatting, synthetic transaction reference generators). |

## Planned API Capabilities

1. **Transaction Input & Validation** — Accept anonymized transaction features (`Time`, `Amount`, `V1`–`V28`, optional `user_id`).
2. **Fraud Prediction & Probability** — Return `predicted_class` (`0`/`1`) and `fraud_probability` (`0.0`–`1.0`).
3. **Risk Classification** — Map probabilities into **Low Risk**, **Medium Risk**, or **High Risk**.
4. **MySQL Persistence** — Store transactions, predictions, and High Risk alerts.
5. **History, Performance & Monitoring** — Serve prediction history, `model_metrics`, and `monitoring_logs`.
6. **API Health Checks** — Verify API uptime, loaded model version, and MySQL connectivity.
