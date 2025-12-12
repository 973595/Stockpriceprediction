import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.title("1-Day Ahead Stock Price Prediction")

# Load model & scaler
model = joblib.load("rf_model.pkl")
scaler = joblib.load("rf_scaler.pkl")

st.subheader("Enter the previous day's closing price")

# Input
last_price = st.number_input("Yesterday's Closing Price", min_value=0.0, format="%.2f")

if st.button("Predict Next-Day Price"):
    
    # Create a dataframe with ALL 20 features
    data = {
        "MACD": [0.0],
        "RSI": [0.0],
        "LinearRegressionSlope": [0.0],
        "S.D": [0.0],
        "Volume": [0.0],
    }

    # Create lag features (all filled with last_price)
    for lag in range(1, 11):
        data[f"close_lag_{lag}"] = [last_price]

    # Rolling statistics (cannot compute, so zero)
    data["roll_mean_7"] = [0.0]
    data["roll_std_7"] = [0.0]
    data["roll_mean_14"] = [0.0]
    data["roll_std_14"] = [0.0]

    # Return (no previous price)
    data["return_1"] = [0.0]

    df = pd.DataFrame(data)

    # Scale the input
    X_scaled = scaler.transform(df)

    # Predict next-day return
    predicted_return = model.predict(X_scaled)[0]

    # Convert return → price
    predicted_price = last_price * (1 + predicted_return)

    st.success(f"Predicted next-day price: {predicted_price:.2f}")