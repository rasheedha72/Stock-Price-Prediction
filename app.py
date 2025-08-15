import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from io import BytesIO

st.set_page_config(page_title="📈 Stock Price Predictor (LSTM)", layout="centered")
st.title("📈 Stock Price Predictor (LSTM based)")
st.write("Upload a CSV file with **Date** and **Close** columns for 2024 data")

# File uploader
uploaded_file = st.file_uploader("Upload your 2024 stock price CSV", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    if 'Date' not in df.columns or 'Close' not in df.columns:
        st.error("CSV must have 'Date' and 'Close' columns.")
        st.stop()
    
    # Preprocess
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    data = df[['Close']].values
    
    # Scale data
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)

    # Prepare LSTM sequences
    X_train, y_train = [], []
    for i in range(60, len(scaled_data)):
        X_train.append(scaled_data[i-60:i, 0])
        y_train.append(scaled_data[i, 0])
    
    X_train, y_train = np.array(X_train), np.array(y_train)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

    # Build LSTM model
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(60, 1)),
        LSTM(50),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    with st.spinner("Training LSTM model..."):
        model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)

    # Predict 365 days for 2025
    input_seq = scaled_data[-60:].flatten().tolist()
    future_preds = []

    for _ in range(365):
        input_arr = np.array(input_seq[-60:]).reshape(1, 60, 1)
        pred = model.predict(input_arr, verbose=0)
        future_preds.append(pred[0][0])
        input_seq.append(pred[0][0])

    predicted_2025 = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1)).flatten()

    # Create prediction DataFrame
    pred_df = pd.DataFrame({
        'Date': pd.date_range(start='2025-01-01', periods=365, freq='B'),  # Weekdays only
        'Predicted_Close_2025': predicted_2025
    })

    # Plotting
    st.subheader("📊 Predicted 2025 Daily Closing Prices")
    fig, ax = plt.subplots()
    ax.plot(pred_df['Date'], pred_df['Predicted_Close_2025'], label='Predicted Close')
    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted Close Price")
    ax.set_title("Predicted Stock Prices for 2025 (Weekdays)")
    ax.legend()
    st.pyplot(fig)

    # Monthly averages
    pred_df['Month'] = pred_df['Date'].dt.month_name()
    monthly_avg = pred_df.groupby('Month')['Predicted_Close_2025'].mean().reindex([
        'January', 'February', 'March', 'April', 'May', 'June',
        'July', 'August', 'September', 'October', 'November', 'December'
    ])

    st.subheader("📅 Monthly Average Predicted Prices (2025)")
    st.dataframe(monthly_avg.round(2))

    # Download CSV
    st.subheader("⬇️ Download Predictions")
    csv_buffer = BytesIO()
    pred_df.to_csv(csv_buffer, index=False)
    st.download_button("Download CSV", data=csv_buffer.getvalue(), file_name="predicted_2025.csv", mime="text/csv")
