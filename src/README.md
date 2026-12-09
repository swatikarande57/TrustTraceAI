# Source Code (`src/`) — Reusable ML Modules

This folder contains modular, testable Python code extracted from experimentation so the ML pipeline is clean, repeatable, and free of data leakage.

## Subfolders

- `data_processing/` — Dataset loading, schema validation, data cleaning, stratified train-test splitting, and train-only scaling/resampling utilities.
- `feature_engineering/` — Derived features (from `Time`, `Amount`, and `V1`–`V28`), correlation checks, and feature selection pipelines.
- `model_training/` — Training wrappers for Logistic Regression, Random Forest, XGBoost, and LightGBM across Versions 1, 2, and 3.
- `evaluation/` — Computation of Confusion Matrix, Precision, Recall, F1-score, False Positive Rate (FPR), Precision-Recall AUC (PR-AUC), threshold optimization, and error analysis.
- `model_selection/` — Cross-version model comparison, final winner selection, and model serialization with version metadata.
- `utils/` — Shared logging, configuration loaders, and file/path helpers.

*Note: Individual `.py` files will be created progressively during the ML implementation milestones.*
