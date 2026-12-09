# Database Directory (`database/`)

Contains the **MySQL** database schema plan and setup documentation for TrustTrace AI.

*Status: Placeholder schema created. Executable SQL DDL and MySQL queries will be implemented in the Database Setup milestone.*

## Files

- `schema.sql` — Placeholder blueprint defining the 8 planned tables (`users`, `transactions`, `model_versions`, `predictions`, `actual_labels`, `fraud_alerts`, `model_metrics`, `monitoring_logs`), their keys, relationships, and security rules.

## Key Design Rules

1. **Zero Sensitive Payment Credentials:** Never store full card numbers, CVVs, PINs, or raw payment secrets.
2. **Synthetic / Anonymized IDs:** Use synthetic references (`transaction_ref`, `user_id`) alongside anonymized dataset features.
3. **Delayed Ground Truth:** Confirmed labels are stored separately in `actual_labels` so performance metrics are computed only against verified ground truth.

See [docs/database_design.md](../docs/database_design.md) for the full Entity Relationship Diagram (ERD) and column specifications.
