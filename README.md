# 📉 Customer Churn Predictor

A machine learning model that predicts whether a telecom customer will leave (churn) based on their account information and usage patterns.

Built by **Moin Khan** | April 2026

---

## 🧠 Problem Statement

Telecom companies lose millions every year to customer churn. Acquiring a new customer costs 5x more than retaining an existing one. This model identifies **which customers are likely to leave before they actually do** — giving the business time to intervene.

---

## 📊 Dataset

- **Source:** Telco Customer Churn Dataset
- **Rows:** 7,043 customers
- **Features:** 21 (after cleaning → 26 encoded features)
- **Target:** `Churn` — Yes (left) or No (stayed)
- **Class distribution:** 73.5% No, 26.5% Yes → imbalanced

---

## ⚙️ Approach

### Data Cleaning
- Dropped `customerID` — no predictive value
- Converted `TotalCharges` from string to float
- Filled 11 missing `TotalCharges` values with column mean

### Feature Encoding
- Binary columns (`Yes`/`No`) → mapped to `1`/`0`
- `"No internet service"` and `"No phone service"` → treated as `No` (semantically identical)
- Multi-value columns (`Contract`, `InternetService`, `PaymentMethod`) → one-hot encoded

### Model
- **Algorithm:** Random Forest Classifier
- **Trees:** 100
- **Max Depth:** 13 (found via depth search from 3–20)
- **Class Weight:** `balanced` (handles 73/27 imbalance)

---

## 📈 Results

| Metric | Score |
|--------|-------|
| Training Accuracy | 94.53% |
| Testing Accuracy | 80.27% |
| Overfit Gap | 14.26% |

---

## 🔍 Top 10 Most Important Features

| Feature | Importance |
|---------|-----------|
| TotalCharges | 15.14% |
| MonthlyCharges | 14.54% |
| tenure | 14.52% |
| Contract_Month-to-month | 11.42% |
| Contract_Two year | 5.49% |
| InternetService_Fiber optic | 4.43% |
| PaymentMethod_Electronic check | 3.27% |
| InternetService_No | 2.38% |
| PaperlessBilling | 2.30% |
| OnlineSecurity | 2.23% |

---

## 💡 Business Insights

- **High monthly charges + low tenure** = highest churn risk
- **Month-to-month contracts** churn significantly more than yearly contracts
- **Electronic check** users are more likely to churn than auto-payment users
- **Recommended action:** Target month-to-month customers with high charges and offer loyalty discounts or contract upgrades

---

## 🛠️ Tech Stack

- Python 3.14
- Pandas 3.0
- Scikit-learn 1.8

---

## 🚀 How to Run

```bash
git clone https://github.com/codemoinkhan/customer-churn-predictor.git
cd customer-churn-predictor
pip install pandas scikit-learn
python churn.py
```