from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from pathlib import Path
import pandas as pd

app = FastAPI(title="Fraud Detection API")

MODEL_PATH = Path("models/fraud_model.joblib")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

class Transaction(BaseModel):
    features: list[float]

@app.get("/")
def home():
    return {"message": "Fraud Detection API is running"}

@app.post("/predict")
def predict(transaction: Transaction):
    if model is None:
        return {"error": "Model not found. Run train_model.py first."}

    columns = [f"V{i}" for i in range(1, 29)]
    columns = ["Time"] + columns + ["Amount"]

    df = pd.DataFrame([transaction.features], columns=columns)
    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])

    return {
        "fraud_prediction": prediction,
        "fraud_probability": probability
    }
