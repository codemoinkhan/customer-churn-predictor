# ─────────────────────────────────────────────────────────────
# Customer Churn Predictor
# By Moin Khan | April 2026
#
# Problem: Predict which telecom customers will churn (leave)
# Algorithm: Random Forest Classifier
# Dataset: Telco Customer Churn (7043 customers, 21 features)
# ─────────────────────────────────────────────────────────────

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD DATA
# ─────────────────────────────────────────────────────────────

df = pd.read_csv("https://raw.githubusercontent.com/dsrscientist/DSData/refs/heads/master/Telecom_customer_churn.csv")


# ─────────────────────────────────────────────────────────────
# STEP 2 — CLEAN DATA
# ─────────────────────────────────────────────────────────────

# Drop customerID — no predictive value
df = df.drop("customerID", axis=1)

# TotalCharges is stored as string — convert to float
# errors="coerce" replaces invalid values with NaN
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill 11 missing TotalCharges with column mean
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())


# ─────────────────────────────────────────────────────────────
# STEP 3 — ENCODE CATEGORICAL COLUMNS
# ─────────────────────────────────────────────────────────────

# Binary columns — Yes=1, No=0
# "No internet service" is semantically the same as "No"
binary_yes_no = [
    "Partner", "Dependents", "PhoneService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "PaperlessBilling", "Churn"
]

for col in binary_yes_no:
    df[col] = df[col].map({"Yes": 1, "No": 0, "No internet service": 0})

# Gender — Male=1, Female=0
df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

# MultipleLines — "No phone service" is semantically the same as "No"
df["MultipleLines"] = df["MultipleLines"].map({
    "Yes": 1,
    "No": 0,
    "No phone service": 0
})

# Multi-value columns — one-hot encoding
# Creates a separate binary column for each unique value
df = pd.get_dummies(df, columns=["InternetService", "Contract", "PaymentMethod"], dtype=int)


# ─────────────────────────────────────────────────────────────
# STEP 4 — SPLIT DATA
# ─────────────────────────────────────────────────────────────

X = df.drop("Churn", axis=1)   # 26 features
y = df["Churn"]                 # target — 0=stayed, 1=churned

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 80% train, 20% test
    random_state=42     # reproducible split
)

print(f"Features:         {X.shape}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")


# ─────────────────────────────────────────────────────────────
# STEP 5 — TRAIN MODEL
# ─────────────────────────────────────────────────────────────

# max_depth=13 found via depth search (range 3-20)
# class_weight="balanced" handles imbalanced churn data (73/27 split)
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=13,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)
print("\nModel trained.")


# ─────────────────────────────────────────────────────────────
# STEP 6 — EVALUATE MODEL
# ─────────────────────────────────────────────────────────────

train_pred = model.predict(X_train)
test_pred  = model.predict(X_test)

train_acc = accuracy_score(y_train, train_pred)
test_acc  = accuracy_score(y_test, test_pred)

print(f"\nTraining Accuracy: {train_acc*100:.2f}%")
print(f"Testing Accuracy:  {test_acc*100:.2f}%")
print(f"Overfit Gap:       {(train_acc - test_acc)*100:.2f}%")


# ─────────────────────────────────────────────────────────────
# STEP 7 — FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────

importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False).head(10)

print("\nTop 10 most important features:")
print("─" * 40)
for feature, value in importance.items():
    print(f"{feature:<40} {value*100:.2f}%")