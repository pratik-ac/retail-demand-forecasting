"""
Exercise C — Filtering data

1. Display rows where sales > 20.
2. Display rows where sales < 10.
3. Count how many rows have sales > 20.
4. Calculate the average sales for rows where sales > 20.
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")


print(df[df["sales"] > 20])

print(df[df["sales"] < 10])

filter_sale = df[df["sales"] > 20]

print(filter_sale.count())
# count() returns the number of non-null values in each column, not a single row count.

# If you want the actual number of matching rows, use len
print(len(filter_sale))

print(filter_sale["sales"].mean())
