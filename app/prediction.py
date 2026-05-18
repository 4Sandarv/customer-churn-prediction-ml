import joblib
import pandas as pd
import numpy as np

# Load Saved Files
model = joblib.load("models/churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")
label_encoders = joblib.load(
    "models/label_encoders.pkl"
)

def preprocess_input(data):

    df = pd.DataFrame([data])

    # Apply label encoding for categorical columns
    for col, le in label_encoders.items():
        if col in df.columns:
            df[col] = le.transform(df[col])

    # Get feature names that the scaler expects
    feature_names = scaler.get_feature_names_out() if hasattr(scaler, 'get_feature_names_out') else None
    
    # Reorder columns to match training data
    if feature_names is not None:
        # Add missing columns with default values
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[feature_names]
    
    scaled_data = scaler.transform(df)

    return scaled_data

def predict_churn(data):

    processed_data = preprocess_input(data)

    prediction = model.predict(processed_data)[0]

    probability = model.predict_proba(
        processed_data
    )[0][1]

    return prediction, probability