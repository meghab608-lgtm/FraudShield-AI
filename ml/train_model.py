import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Load dataset
data = pd.read_csv("data/transactions.csv")

features = [
    "amount",
    "transaction_hour",
    "transactions_last_24h",
    "distance_from_home",
    "is_foreign_transaction"
]

X = data[features]
y = data["is_fraud"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, predictions, zero_division=0))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

print("\nROC-AUC SCORE")
print(roc_auc_score(y_test, probabilities))

# Save trained model
joblib.dump(
    {"model": model, "features": features},
    "artifacts/fraud_model.pkl"
)

print("\nModel saved successfully!")
