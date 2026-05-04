import streamlit as st
import pandas as pd
import requests
import time

st.title("Real-Time Fraud Dashboard")

# Load dataset (real header is row 2)
df = pd.read_csv(
    "data/fraud_detection_dataset.csv",
    encoding="cp1252",
    header=1
)

# Clean columns
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace(" ", "_")

placeholder = st.empty()

for _, row in df.iterrows():

    # Select only the same columns used during training
    features = row[[
        "Amount_USD",
        "Merchant",
        "Merchant_Category",
        "Location",
        "Device_Type",
        "Card_Type"
    ]].copy()

    # Convert categorical to numeric
    for col in [
        "Merchant",
        "Merchant_Category",
        "Location",
        "Device_Type",
        "Card_Type"
    ]:
        features[col] = pd.Categorical([features[col]]).codes[0]

    response = requests.post(
        "http://127.0.0.1:8000/predict",
        json={"sequence": [[float(x) for x in features.values]]}
    )

    # Debug output
    st.write("Status Code:", response.status_code)
    st.write("Response:", response.text)

    if response.status_code != 200:
        st.error("API request failed")
        st.stop()

    result = response.json()

    display_data = {
        "Transaction_ID": row["Transaction_ID"],
        "Amount_USD": row["Amount_USD"],
        "Merchant": row["Merchant"],
        "Fraud_Probability": result.get("fraud_probability", "N/A")
    }

    placeholder.table(pd.DataFrame([display_data]))

    if "fraud_probability" in result and result["fraud_probability"] > 0.8:
        st.error("⚠ Fraud Alert!")

    time.sleep(2)