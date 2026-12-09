# Automated Tests (`tests/`)

Holds unit and integration tests using `pytest` to verify data integrity, ML rules, and FastAPI behavior.

*Status: Architecture & test categories planned. Test suites will be written alongside each implementation milestone.*

## Subfolders

- `test_data_processing/` — Verifies dataset schema checks, train-test stratification, and **zero data leakage** (confirming the test set is never resampled or used to fit scalers).
- `test_models/` — Verifies model loading, output probability bounds (`[0, 1]`), risk-tier mapping (`Low Risk`, `Medium Risk`, `High Risk`), and metric calculation functions.
- `test_backend/` — Verifies FastAPI request validation, error handling, health checks, and rejection of sensitive payment fields (card numbers, CVV, PINs).
