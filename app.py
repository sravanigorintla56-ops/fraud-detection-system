import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Fraud Detection System", layout="wide")

st.title("Credit Card Fraud Detection System")

MODEL_PATH = Path("models/fraud_model.joblib")

if not MODEL_PATH.exists():
    st.warning("Model not found. Run `python train_model.py` first.")
else:
    model = joblib.load(MODEL_PATH)

    st.write("Upload a CSV file with the same columns as the Kaggle credit card dataset, excluding `Class`.")
    uploaded_file = st.file_uploader("Upload transaction CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        predictions = model.predict(df)
        probabilities = model.predict_proba(df)[:, 1]

        results = df.copy()
        results["fraud_prediction"] = predictions
        results["fraud_probability"] = probabilities

        st.subheader("Prediction Results")
        st.dataframe(results)
