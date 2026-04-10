import streamlit as st
import joblib
import numpy as np
import datetime

model = joblib.load("fraud_model.pkl")

st.title("💳 Fraud Detection System")

amount = st.number_input("Transaction Amount")
merchant = st.number_input("Merchant (encoded)")
location = st.number_input("Location (encoded)")
customer = st.number_input("Customer ID (encoded)")

if st.button("Predict"):
    data = np.array([[amount, merchant, location, customer]])
    
    prob = model.predict_proba(data)[0][1]
    
    if prob > 0.3:
        st.error("⚠️ Fraud Detected")
    else:
        st.success("✅ Legit Transaction")