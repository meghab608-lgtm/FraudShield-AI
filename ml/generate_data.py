import numpy as np
import pandas as pd

np.random.seed(42)
n = 10000

data = pd.DataFrame({
    "transaction_id": range(1, n + 1),
    "amount": np.random.exponential(100, n).round(2),
    "transaction_hour": np.random.randint(0, 24, n),
    "transactions_last_24h": np.random.poisson(3, n),
    "distance_from_home": np.random.exponential(20, n).round(2),
    "is_foreign_transaction": np.random.choice([0, 1], n, p=[0.9, 0.1])
})

fraud_score = (
    (data["amount"] > 300).astype(int) * 2 +
    (data["transaction_hour"].isin([0, 1, 2, 3, 4])).astype(int) * 2 +
    (data["transactions_last_24h"] > 6).astype(int) * 2 +
    (data["distance_from_home"] > 50).astype(int) * 2 +
    data["is_foreign_transaction"] * 2
)

probability = 1 / (1 + np.exp(-(fraud_score - 5)))
data["is_fraud"] = np.random.binomial(1, probability)

data.to_csv("data/transactions.csv", index=False)

print("Dataset created successfully!")
print(data.head())
print("\nFraud distribution:")
print(data["is_fraud"].value_counts())
