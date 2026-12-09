# Machine Learning Pipeline & Three Progressive Versions

## 1. Modular ML Pipeline Architecture

Every ML experiment in TrustTrace AI follows a clean, reproducible sequence:

```text
Dataset (datasets/raw/)
   ↓
Data Understanding (shapes, types, class distribution)
   ↓
Data Cleaning (duplicates, missing-value checks, schema verification)
   ↓
Exploratory Data Analysis (EDA: Time/Amount distributions, fraud vs legit patterns)
   ↓
Train-Test Split (STRATIFIED — BEFORE any resampling!)
   ↓
Preprocessing (scaling Time & Amount fitted ONLY on training data)
   ↓
Feature Engineering (Version 2 & 3: derived signals from Time, Amount, V1–V28)
   ↓
Imbalance Handling (APPLIED ONLY TO TRAINING DATA — never to test data)
   ↓
Model Training (Version 1 → Version 2 → Version 3)
   ↓
Model Evaluation (Precision, Recall, F1, FPR, PR-AUC, Confusion Matrix)
   ↓
Model Comparison (untouched, shared imbalanced test set)
   ↓
Final Model Selection & Threshold Optimization
   ↓
Model Saving & Versioning (models/version_1, version_2, version_3)
```

---

## 2. Non-Negotiable Anti-Leakage & Evaluation Rules

1. **Split Before Resampling:** Always split the original dataset into training and test sets first (using stratified splitting to preserve the ~0.172% fraud ratio in both splits).
2. **Resample Training Data Only:** Apply random undersampling, SMOTE, or class-weighting **only** on the training folds/set.
3. **Keep the Test Set Untouched:** Never oversample, undersample, or modify the distribution of the final test set. Real-world production traffic is imbalanced; our test set must reflect reality.
4. **Prevent Data Leakage:** Fit scalers (`StandardScaler`, `RobustScaler`), feature selectors, and imputer/transformer parameters **only** on training data, then `.transform()` validation/test data.
5. **Fair Cross-Version Comparison:** Evaluate Version 1, Version 2, and Version 3 on the **exact same untouched test split**.
6. **Do Not Use Accuracy as the Primary Metric:** Accuracy hides failure on rare fraud cases.

---

## 3. Why These Evaluation Metrics Matter (Beginner-Friendly Guide)

| Metric | What It Means in Plain English | Why It Matters in Fraud Detection |
| :--- | :--- | :--- |
| **Confusion Matrix** | A 2×2 table showing True Positives (caught fraud), False Positives (false alarms), True Negatives (correctly cleared), and False Negatives (missed fraud). | Shows the exact business trade-off between catching fraud and annoying customers. |
| **Precision** | Out of all transactions we flagged as fraud, how many were *actually* fraud? | High Precision = fewer false alarms for customers and analysts. |
| **Recall** | Out of all *actual* frauds, how many did we successfully catch? | High Recall = fewer stolen funds slipping through undetected. |
| **F1-Score** | The harmonic mean combining Precision and Recall into one balanced number. | Useful single summary when balancing fraud capture vs. false alarms. |
| **False Positive Rate (FPR)** | Out of all legitimate transactions, what percentage were wrongly flagged as fraud? | Even a 1% FPR on millions of transactions causes thousands of blocked genuine cards. |
| **PR-AUC (Precision-Recall AUC)** | Area under the Precision-Recall curve across all probability thresholds. | Much more informative than ROC-AUC on extreme imbalance (~0.172% fraud). |

---

## 4. The Three Progressive Machine Learning Versions

### VERSION 1 – BEGINNER: Basic Fraud Detection
- **Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Logistic Regression.
- **Purpose:** Build a clean, end-to-end working baseline so every foundational concept is understood.
- **Included Modules:**
  1. Problem understanding
  2. Dataset loading
  3. Data understanding
  4. Data cleaning
  5. Exploratory Data Analysis (EDA)
  6. Data preprocessing (scaling `Time` and `Amount`)
  7. Stratified train-test splitting
  8. Random undersampling (on training split only)
  9. Logistic Regression
  10. Model training
  11. Model testing (on untouched imbalanced test set)
  12. Confusion matrix
  13. Precision
  14. Recall
  15. F1-score

### VERSION 2 – INTERMEDIATE: Feature Engineering
- **Purpose:** Improve fraud detection without jumping straight to complex models, by creating stronger signals and systematically comparing against Version 1.
- **Additions Over Version 1:**
  1. Feature engineering (e.g., cyclical/hour features from `Time`, log-transformed/scaled `Amount`, interaction or statistical aggregations across `V1`–`V28` — strictly derived from existing columns)
  2. Feature selection
  3. Correlation analysis
  4. Feature importance / coefficient analysis
  5. Improved preprocessing pipeline
  6. Model retraining
  7. Error analysis (inspecting False Positives & False Negatives)
  8. Version 1 vs. Version 2 comparison on the same untouched test set

### VERSION 3 – ADVANCED: Smart Fraud Detection
- **Models Compared:**
  - Logistic Regression
  - Random Forest
  - XGBoost
  - LightGBM
- **Additions Over Version 2:**
  1. Advanced class imbalance handling (e.g., class weights, `scale_pos_weight`, SMOTE/undersampling inside cross-validation pipelines)
  2. Hyperparameter tuning
  3. Stratified K-fold cross-validation
  4. **Threshold optimization** (tuning probability cutoff instead of blindly using `0.50`, plus mapping probabilities to Low / Medium / High risk tiers)
  5. Systematic model comparison (using Precision, Recall, F1, FPR, PR-AUC, Confusion Matrix)
  6. Deep error analysis
  7. Justified final model selection (balancing high fraud capture with controlled false alarms)
  8. Model serialization (`joblib` / pipeline bundle)
  9. Model versioning (`models/version_3/` + `model_versions` registry)
