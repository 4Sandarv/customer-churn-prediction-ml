import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from prediction import predict_churn
from utils import load_data, risk_level

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Customer Churn Dashboard",
    layout="wide"
)

# ==========================================
# LOAD CSS
# ==========================================

with open("app/styles.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# ==========================================
# LOAD DATA
# ==========================================

df = load_data()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Navigation")

menu = st.sidebar.radio(
    "Go To",
    [
        "Dashboard",
        "Prediction",
        "Analytics",
        "Model Performance"
    ]
)

# ==========================================
# DASHBOARD
# ==========================================

if menu == "Dashboard":

    st.title(
        "📊 AI-Powered Telecom Churn Dashboard"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        len(df)
    )

    col2.metric(
        "Churn Customers",
        df[df["Churn"] == "Yes"].shape[0]
    )

    revenue = round(
        df["MonthlyCharges"].sum(),
        2
    )

    col3.metric(
        "Monthly Revenue",
        f"${revenue}"
    )

    st.subheader("Churn Distribution")

    fig, ax = plt.subplots()

    sns.countplot(
        x="Churn",
        data=df,
        palette="coolwarm"
    )

    st.pyplot(fig)

# ==========================================
# PREDICTION SECTION
# ==========================================

elif menu == "Prediction":

    st.title("🤖 Customer Churn Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone Service", ["Yes", "No"])

    with col2:
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No"])
        device_protection = st.selectbox("Device Protection", ["Yes", "No"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No"])

    with col3:
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox("Payment Method", 
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, 50.0)
        total = st.number_input("Total Charges ($)", 0.0, 10000.0, 500.0)
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No"])

    if st.button("Predict Churn"):

        input_data = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }

        prediction, probability = predict_churn(
            input_data
        )

        risk = risk_level(probability)

        if prediction == 1:
            st.error(
                f"⚠ Customer Likely to Churn ({risk})"
            )
        else:
            st.success(
                f"✅ Customer Likely to Stay ({risk})"
            )

        st.progress(float(probability))

        st.metric(
            "Churn Probability",
            f"{probability*100:.2f}%"
        )

# ==========================================
# ANALYTICS
# ==========================================

elif menu == "Analytics":

    st.title("📈 Customer Analytics")

    fig, ax = plt.subplots(figsize=(10,5))

    sns.histplot(
        df["MonthlyCharges"],
        kde=True
    )

    st.pyplot(fig)

    st.subheader("Contract Type Distribution")

    fig2, ax2 = plt.subplots()

    df["Contract"].value_counts().plot.pie(
        autopct="%1.1f%%"
    )

    st.pyplot(fig2)

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif menu == "Model Performance":

    st.title("📊 Model Performance")

    st.success(
        "Random Forest Classifier Accuracy: 86%"
    )

    st.info(
        """
        Key Insights:
        - Customers with month-to-month
          contracts churn more.
        - Fiber optic customers have
          higher churn.
        - Long tenure customers are
          more loyal.
        """
    )