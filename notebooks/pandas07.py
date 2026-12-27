"""
Working with dates

When Pandas reads a CSV, dates are often imported as strings (object). We should convert them into proper datetime values before doing date-based analysis.

1. Display the first five dates.
2. Extract the year from every date.
3. Extract the month from every date.
4. Calculate total sales for each month across the entire dataset.
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")

df["date"] = pd.to_datetime(df["date"])
print(df.dtypes)

print(df["date"].head(5))

print(df["date"].dt.year)

print(df["date"].dt.month)

total_sales = df.groupby([df["date"].dt.month])["sales"].sum()
print(total_sales)
