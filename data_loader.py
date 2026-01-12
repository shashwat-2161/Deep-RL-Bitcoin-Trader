import yfinance as yf
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator

def fetch_and_process_data(symbol="BTC-USD", start="2018-01-01", end="2025-01-01"):
    print(f"--- Downloading {symbol} Data ---")
    df = yf.download(symbol, start=start, end=end, interval="1d")
    
    # 1. Handle MultiIndex columns (yfinance update fix)
    # If columns are tuples like ('Close', 'BTC-USD'), flatten them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # 2. Add Technical Indicators (Feature Engineering)
    # RSI (Relative Strength Index): Helps AI spot 'Overbought' conditions
    rsi = RSIIndicator(close=df["Close"], window=14)
    df["RSI"] = rsi.rsi()

    # 3. Clean Data
    df.dropna(inplace=True) # Remove the first 14 days (NaN RSI)
    
    # 4. Save
    filename = "btc_data_processed.csv"
    df.to_csv(filename)
    print(f"Data saved to {filename} ({len(df)} rows)")
    print(df.head())
    return df

if __name__ == "__main__":
    fetch_and_process_data()