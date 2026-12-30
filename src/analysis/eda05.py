"""
Inspect the date boundaries
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")
df["date"] = pd.to_datetime(df["date"])

print(f"Start date: {df['date'].min()}")
print(f"End date: {df['date'].max()}")
print(f"Total unique dates: {df['date'].nunique()}")
