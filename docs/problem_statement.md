# Problem Statement & Dataset Specification

## 1. The Real-World Problem

Credit card fraud causes billions of dollars in losses worldwide every year. Financial institutions face a two-sided challenge:

1. **Missed Fraud (False Negatives):** Rule-based systems rely on rigid manual rules (e.g., "flag any purchase over \$1,000"). Fraudsters quickly learn to bypass static rules using smaller, rapid, or unusual transactions.
2. **Too Many False Alarms (False Positives):** Overly sensitive systems block genuine customers while they travel or shop online. False declines hurt customer trust and create heavy manual review workloads for fraud analysts.

Therefore, a modern fraud detection system must go beyond simple "yes/no" rules or misleading overall accuracy. It must output calibrated **fraud probabilities**, support **risk-based decision thresholds**, and **monitor itself over time** as fraud patterns evolve.

---

## 2. Binary Classification Formulation

TrustTrace AI models fraud detection as a **binary classification** problem:

| Class Label | Meaning | Description |
| :--- | :--- | :--- |
| **`0`** | **Legitimate Transaction** | Normal, authorized purchase by the cardholder. |
| **`1`** | **Fraudulent Transaction** | Unauthorized or suspicious transaction requiring alert/review. |

Instead of only outputting `0` or `1`, the production system predicts a **fraud probability** $P(\text{Fraud}) \in [0, 1]$, which is mapped to three actionable risk levels:
- **Low Risk:** Minimal likelihood of fraud; transaction proceeds normally.
- **Medium Risk:** Borderline score; may trigger step-up verification or secondary logging.
- **High Risk:** High probability of fraud; triggers a `fraud_alerts` entry for immediate review.

---

## 3. Why Extreme Class Imbalance Makes This Hard

In real banking data, fraud is rare. In our dataset:
- **Total transactions:** `284,807`
- **Legitimate transactions (`Class = 0`):** `284,315` (~99.828%)
- **Fraudulent transactions (`Class = 1`):** `492` (~0.172%)

### Why "Accuracy" Is Misleading
If a model blindly predicts **`0` (Legitimate)** for every single transaction:
$$\text{Accuracy} = \frac{284,315}{284,807} \approx 99.83\%$$
Yet **0 out of 492 frauds** are detected! That is why TrustTrace AI **never uses accuracy as its primary metric**, and instead relies on **Precision, Recall, F1-score, False Positive Rate (FPR), Precision-Recall AUC (PR-AUC), and the Confusion Matrix**.

---

## 4. Dataset Reference

- **Source:** [Kaggle – Credit Card Fraud Detection (ULB Machine Learning Group)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Note:** The dataset is **not** downloaded automatically and must **not** be committed to Git. Place the downloaded file manually inside `datasets/raw/`.

### Original Columns (Do Not Invent Extra Raw Columns)

| Column | Type | Description |
| :--- | :--- | :--- |
| `Time` | Numeric | Seconds elapsed between this transaction and the first transaction in the dataset. |
| `V1` – `V28` | Numeric | 28 anonymized features generated via **Principal Component Analysis (PCA)** to protect cardholder confidentiality. |
| `Amount` | Numeric | Transaction amount. |
| `Class` | Binary (`0` / `1`) | Target variable: `0` = Legitimate, `1` = Fraudulent. |

> [!NOTE]
> Because `V1`–`V28` are already PCA-transformed for privacy, we do not know their exact original business names. All engineered features in Version 2 must be legitimately derived from existing columns (`Time`, `Amount`, `V1`–`V28`) without inventing fake card numbers, merchant names, or private personal attributes as raw dataset columns.
