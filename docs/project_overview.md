# Project Overview — TrustTrace AI

**Full Title:** TrustTrace AI – An Intelligent Credit Card Fraud Detection and Continuous Model Monitoring System Using Machine Learning

## 1. What Is TrustTrace AI? (In Simple Language)

Imagine a bank processing thousands of credit card payments every minute. Most of those payments are completely normal—like buying groceries or paying an electricity bill. A tiny fraction (fewer than 2 in every 1,000 transactions) are stolen or fraudulent.

If the bank uses a system that is **too strict**, honest customers get their cards blocked at checkout (called a **false alarm** or **false positive**), which frustrates users. If the system is **too relaxed**, fraudsters steal money before anyone notices (called a **missed fraud** or **false negative**).

**TrustTrace AI** is an end-to-end machine learning system designed to solve this balance. It:
1. **Analyzes** incoming credit card transaction details using trained machine learning models.
2. **Scores** each transaction with a fraud probability (from `0.0` to `1.0`) and assigns a clear risk level (**Low Risk**, **Medium Risk**, or **High Risk**).
3. **Stores** anonymized transaction records, predictions, and fraud alerts safely in a **MySQL** database.
4. **Monitors** itself continuously—tracking whether incoming transaction patterns are changing (**data drift**) and measuring real-world model accuracy **only after verified fraud confirmations arrive**.
5. **Visualizes** everything in an interactive **Streamlit** dashboard so analysts and engineers can inspect alerts, compare models, and manage model versions.

---

## 2. Project Category

- **Machine Learning** (Imbalanced Binary Classification)
- **Financial Technology (FinTech)**
- **Fraud Detection**
- **Real-Time Transaction Analysis** (via FastAPI, with optional future Kafka streaming)
- **MLOps / Model Monitoring** (Performance Tracking & Data Drift Detection)

---

## 3. Core Objectives

| Objective | Why It Matters |
| :--- | :--- |
| **Detect Fraudulent Transactions** | Catch suspicious activity early to reduce financial loss. |
| **Assign Risk Scores & Tiers** | Help fraud teams prioritize **High Risk** alerts instead of treating every transaction identically. |
| **Control False Alarms** | Keep legitimate customers from facing unnecessary card declines. |
| **Avoid Accuracy Trap** | Because fraud is ~0.172% of data, a dumb model predicting "Legitimate" for everything gets 99.83% accuracy while catching zero fraud. We optimize **Precision, Recall, F1, FPR, and PR-AUC** instead. |
| **Build Progressive ML Versions** | Learn and improve systematically across **Version 1 (Beginner)**, **Version 2 (Intermediate)**, and **Version 3 (Advanced)**. |
| **Persist Records in MySQL** | Maintain an auditable history of transactions, predictions, model versions, alerts, and delayed ground-truth labels. |
| **Monitor Model Health** | Detect performance drops and data drift before the model silently becomes outdated. |

---

## 4. Key Architectural Principles

1. **Progressive Complexity:** Start with a simple, working Logistic Regression baseline (Version 1), improve it with Feature Engineering (Version 2), and then compare advanced models like Random Forest, XGBoost, and LightGBM with threshold tuning (Version 3).
2. **Strict Anti-Leakage Discipline:** Always split raw data before any resampling. Never resample the test set.
3. **Privacy & Payment Safety:** Never store real card numbers, CVVs, PINs, or payment credentials. Only synthetic or anonymized identifiers are used.
4. **Honest Monitoring:** Never compute Precision, Recall, F1, FPR, or PR-AUC using the model's own predictions as truth. Wait for verified labels (`actual_labels`) from fraud investigations or chargebacks.
5. **Clean Modular Separation:** Keep notebooks, reusable `src/` Python modules, FastAPI backend, MySQL schema, monitoring logic, and Streamlit dashboard cleanly separated.
