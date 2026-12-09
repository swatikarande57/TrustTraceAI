# Datasets Directory

This directory stores raw and processed data for TrustTrace AI. **Dataset files are excluded from Git** via `.gitignore` so large CSVs are never pushed to the repository.

## Subfolders

- `raw/` — Place the original Kaggle dataset (`creditcard.csv`) here manually.
- `processed/` — Stores cleaned splits (`train` / `test`), scaled feature sets, and reference distributions used by the ML pipeline and Evidently drift monitoring.

## How to Obtain the Dataset

1. Download the **Credit Card Fraud Detection** dataset from Kaggle:
   https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Extract `creditcard.csv` into `datasets/raw/creditcard.csv`.
3. Verify the expected dataset shape and class distribution:
   - Total rows: `284,807`
   - Legitimate (`Class = 0`): `284,315`
   - Fraudulent (`Class = 1`): `492` (~0.172%)
   - Columns: `Time`, `V1` through `V28`, `Amount`, `Class`

> [!IMPORTANT]
> Never invent synthetic raw columns outside `Time`, `V1`–`V28`, `Amount`, and `Class`. Never resample the final test split saved in `processed/`.
