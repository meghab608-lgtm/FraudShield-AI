from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.services.predictor import predict_fraud
from app.database import save_prediction, get_predictions

app = FastAPI(
    title="FraudShield AI",
    description="Intelligent Transaction Fraud Detection API",
    version="1.0.0"
)

class Transaction(BaseModel):
    amount: float = Field(gt=0)
    transaction_hour: int = Field(ge=0, le=23)
    transactions_last_24h: int = Field(ge=0)
    distance_from_home: float = Field(ge=0)
    is_foreign_transaction: int = Field(ge=0, le=1)

@app.get("/")
def home():
    return {"message": "Welcome to FraudShield AI"}

@app.post("/predict")
def predict(transaction: Transaction):
    transaction_data = transaction.model_dump()
    result = predict_fraud(transaction_data)
    save_prediction(transaction_data, result)

    return {
        **result,
        "saved_to_database": True
    }

@app.get("/predictions")
def predictions():
    return get_predictions()
