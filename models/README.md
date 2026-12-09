# Models Directory (`models/`)

Stores serialized model artifacts, preprocessing pipelines, decision thresholds, and version metadata for each ML stage.

## Subfolders

- `version_1/` — Baseline Logistic Regression artifacts (Beginner).
- `version_2/` — Feature-engineered model & preprocessing artifacts (Intermediate).
- `version_3/` — Tuned, threshold-optimized production candidate models (Logistic Regression, Random Forest, XGBoost, LightGBM) and the selected winning bundle.

## Versioning Convention

Each saved release should pair its binary artifact (excluded from Git via `.gitignore`) with lightweight JSON metadata recording:
- Version tag (e.g., `v3.0.0`)
- Algorithm name & hyperparameters
- Feature list & preprocessing pipeline reference
- Optimized decision threshold and risk-tier cutoffs (`Low Risk`, `Medium Risk`, `High Risk`)
- Untouched test-set evaluation metrics
