from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_home():
    response = client.get("/")
    assert response.status_code == 200

def test_prediction():
    response = client.post("/predict", json={
        "amount": 950,
        "transaction_hour": 2,
        "transactions_last_24h": 9,
        "distance_from_home": 120,
        "is_foreign_transaction": 1
    })

    assert response.status_code == 200
    assert response.json()["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert response.json()["saved_to_database"] is True

def test_invalid_transaction():
    response = client.post("/predict", json={
        "amount": -10,
        "transaction_hour": 2,
        "transactions_last_24h": 9,
        "distance_from_home": 120,
        "is_foreign_transaction": 1
    })

    assert response.status_code == 422
