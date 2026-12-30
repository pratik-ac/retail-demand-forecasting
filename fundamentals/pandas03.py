"""
Exercise B — Series

1. Extract the sales column.
2. Print its type using type().
3. Print its first 10 values.
4. Calculate its average using .mean().
5. Calculate its total using .sum().
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")

sales = df["sales"]

print(type(sales))

print(sales.head(10))

print(sales.mean())

print(sales.sum())
