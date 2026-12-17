import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.predictor import predict_fraud
from app.database import save_prediction, get_predictions

st.set_page_config(
    page_title="FraudShield AI",
    page_icon="???",
    layout="wide"
)

st.title("??? FraudShield AI")
st.subheader("Intelligent Fraud Detection & Monitoring Dashboard")

# Load dataset
data = pd.read_csv("data/transactions.csv")

# Dashboard metrics
total = len(data)
fraud = int(data["is_fraud"].sum())
legitimate = total - fraud
fraud_percentage = (fraud / total) * 100 if total else 0

col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset Transactions", f"{total:,}")
col2.metric("Fraudulent Transactions", f"{fraud:,}")
col3.metric("Legitimate Transactions", f"{legitimate:,}")
col4.metric("Dataset Fraud Rate", f"{fraud_percentage:.2f}%")

st.divider()

# Charts
left, right = st.columns(2)

with left:
    st.subheader("Transaction Classification")

    chart_data = pd.DataFrame({
        "Type": ["Legitimate", "Fraudulent"],
        "Count": [legitimate, fraud]
    })

    fig = px.pie(
        chart_data,
        names="Type",
        values="Count",
        hole=0.45
    )

    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Transaction Amount Distribution")

    fig = px.histogram(
        data,
        x="amount",
        color="is_fraud",
        nbins=40,
        labels={"is_fraud": "Fraud (1) / Legitimate (0)"}
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# New transaction prediction
st.header("?? Analyze a New Transaction")

with st.form("prediction_form"):
    amount = st.number_input(
        "Transaction Amount",
        min_value=0.01,
        value=950.0
    )

    hour = st.slider("Transaction Hour", 0, 23, 2)

    recent = st.number_input(
        "Transactions in Last 24 Hours",
        min_value=0,
        value=9
    )

    distance = st.number_input(
        "Distance From Home (km)",
        min_value=0.0,
        value=120.0
    )

    foreign = st.selectbox(
        "Foreign Transaction?",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    submitted = st.form_submit_button("Analyze Transaction")

if submitted:
    transaction = {
        "amount": amount,
        "transaction_hour": hour,
        "transactions_last_24h": recent,
        "distance_from_home": distance,
        "is_foreign_transaction": foreign
    }

    result = predict_fraud(transaction)

    save_prediction(transaction, result)

    st.subheader("Prediction Result")

    st.metric(
        "Fraud Probability",
        f"{result['fraud_probability'] * 100:.2f}%"
    )

    if result["risk_level"] == "HIGH":
        st.error("HIGH RISK — Review this transaction")
    elif result["risk_level"] == "MEDIUM":
        st.warning("MEDIUM RISK — Further review recommended")
    else:
        st.success("LOW RISK — No strong fraud signal detected")

    st.write(
        "Model classification:",
        "Potential Fraud" if result["is_fraud"] else "Legitimate"
    )

    st.success("Transaction prediction saved to database!")

st.divider()

# Transaction history
st.header("?? Saved Transaction History")

if st.button("Refresh Transaction History"):
    st.rerun()

history = get_predictions(limit=100)

if history:
    history_df = pd.DataFrame(history)

    st.metric("Saved Predictions", len(history_df))

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Saved Prediction Risk Distribution")

    risk_counts = (
        history_df["risk_level"]
        .value_counts()
        .reset_index()
    )

    risk_counts.columns = ["Risk Level", "Count"]

    fig = px.bar(
        risk_counts,
        x="Risk Level",
        y="Count",
        title="Analyzed Transactions by Risk Level"
    )

    st.plotly_chart(fig, use_container_width=True)

else:
    st.info("No saved predictions yet. Analyze a transaction to get started.")

st.caption(
    "FraudShield AI | Educational MVP using synthetic transaction data."
)

