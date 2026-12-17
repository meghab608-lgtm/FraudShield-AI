import joblib
import pandas as pd

MODEL_PATH = "artifacts/fraud_model.pkl"

def predict_fraud(transaction):
    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    features = saved["features"]

    transaction_df = pd.DataFrame(
        [transaction],
        columns=features
    )

    probability = model.predict_proba(transaction_df)[0][1]
    prediction = int(probability >= 0.5)

    if probability >= 0.7:
        risk = "HIGH"
    elif probability >= 0.4:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "is_fraud": prediction,
        "fraud_probability": round(float(probability), 4),
        "risk_level": risk
    }
