# IMPORT LIBRARIES

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE

# LOAD DATASET
df = pd.read_csv(
    "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# ==========================================
# DATA CLEANING (FIXED VERSION)
# ==========================================

df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges properly
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill missing values safely
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Remove any remaining NaN
df = df.dropna()

# ==========================================
# LABEL ENCODING
# ==========================================

label_encoders = {}

categorical_cols = df.select_dtypes(
    include="object"
).columns

for col in categorical_cols:

    le = LabelEncoder()

    df[col] = le.fit_transform(df[col])

    label_encoders[col] = le

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# ==========================================
# HANDLE IMBALANCE USING SMOTE
# ==========================================

smote = SMOTE(random_state=42)

X, y = smote.fit_resample(X, y)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================
# MODEL TRAINING
# ==========================================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# MODEL EVALUATION
# ==========================================

y_pred = model.predict(X_test)

print("\nAccuracy Score:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==========================================
# SAVE MODELS
# ==========================================

joblib.dump(model, "models/churn_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(label_encoders, "models/label_encoders.pkl")

print("\nModel Saved Successfully!")