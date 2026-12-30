"""
Exercise D — Grouping data

Imagine you want to know the total sales for each store.

Try:
1. Calculate total sales for each store.
2. Calculate average sales for each store.
3. Find which store has the highest total sales.
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")

print(df.columns)

total_sale = df.groupby("store")["sales"].sum()
print(total_sale)

average_sale = df.groupby("store")["sales"].mean()
print(average_sale)

print(total_sale.idxmax(), total_sale.max())
"""
- max() returns the highest total sales value.
- idxmax() returns the store ID associated with that value.
"""
