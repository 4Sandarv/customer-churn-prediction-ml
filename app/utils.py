import pandas as pd

def load_data():

    df = pd.read_csv(
        "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    return df

def risk_level(probability):

    if probability < 0.3:
        return "Low Risk"

    elif probability < 0.7:
        return "Medium Risk"

    else:
        return "High Risk"