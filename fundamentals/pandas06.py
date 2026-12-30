"""
Group by store AND item

The dataset has 10 stores and 50 items. We want to understand how individual products perform in different stores.

1. Calculate total sales for each store-item combination.
2. Calculate average sales for each store-item combination.
3. Find the store-item combination with the highest total sales.
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")

total_sales = df.groupby(["store", "item"])["sales"].sum()
print(total_sales)

total_average = df.groupby(["store", "item"])["sales"].mean()
print(total_average)

print(total_sales.idxmax(), total_sales.max())
