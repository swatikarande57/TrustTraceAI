# Experiments Directory (`experiments/`)

Tracks structured experiment results so every change across Version 1, Version 2, and Version 3 can be compared objectively.

## Subfolders

- `experiment_logs/` — Run-by-run parameters, feature sets, resampling strategies, cross-validation scores, and timestamps.
- `model_comparison/` — Side-by-side comparison tables and error analysis summaries evaluated on the **same untouched imbalanced test set**.

> [!NOTE]
> Never record fabricated or placeholder metric numbers here. Every entry must come from an actual, reproducible experiment run.
