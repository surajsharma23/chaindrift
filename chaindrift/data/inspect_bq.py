import pandas as pd
import numpy as np

csv_path = "C:/Users/suraj/.gemini/antigravity/scratch/ChainDrift/data/bq-results-20261120-160755-1795191014519.csv"
print(f"Reading {csv_path}...")
df = pd.read_csv(csv_path)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nSample data:\n{df.head(3)}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# Timestamp analysis
df['block_timestamp'] = pd.to_datetime(df['block_timestamp'])
print(f"\nTimestamp range: {df['block_timestamp'].min()} to {df['block_timestamp'].max()}")
print(f"Unique source transactions: {df['source_tx_id'].nunique()}")
print(f"Unique target transactions: {df['target_tx_id'].nunique()}")

# Value statistics
print(f"\nInput value stats (Satoshis):\n{df['input_value'].describe()}")
print(f"\nFee stats (Satoshis):\n{df['fee'].describe()}")
