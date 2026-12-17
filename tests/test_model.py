import joblib
import pandas as pd

def test_model_exists():
    saved = joblib.load("artifacts/fraud_model.pkl")
    assert "model" in saved
    assert "features" in saved

def test_model_prediction():
    saved = joblib.load("artifacts/fraud_model.pkl")
    model = saved["model"]
    features = saved["features"]

    sample = pd.DataFrame([{
        "amount": 950,
        "transaction_hour": 2,
        "transactions_last_24h": 9,
        "distance_from_home": 120,
        "is_foreign_transaction": 1
    }], columns=features)

    prediction = model.predict(sample)

    assert prediction[0] in [0, 1]
