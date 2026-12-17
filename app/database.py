import sqlite3
from pathlib import Path

DB_PATH = Path("data/fraudshield.db")

def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)

def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                amount REAL NOT NULL,
                transaction_hour INTEGER NOT NULL,
                transactions_last_24h INTEGER NOT NULL,
                distance_from_home REAL NOT NULL,
                is_foreign_transaction INTEGER NOT NULL,
                is_fraud INTEGER NOT NULL,
                fraud_probability REAL NOT NULL,
                risk_level TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

def save_prediction(transaction, result):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO predictions (
                amount, transaction_hour, transactions_last_24h,
                distance_from_home, is_foreign_transaction,
                is_fraud, fraud_probability, risk_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            transaction["amount"],
            transaction["transaction_hour"],
            transaction["transactions_last_24h"],
            transaction["distance_from_home"],
            transaction["is_foreign_transaction"],
            result["is_fraud"],
            result["fraud_probability"],
            result["risk_level"]
        ))
    return True

def get_predictions(limit=100):
    with get_connection() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
        return [dict(row) for row in rows]

initialize_database()
print("FraudShield database initialized successfully!")
