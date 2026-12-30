"""
Year-month grouping

Let's calculate sales for each individual month, including its year.

1. Create a new column called year_month.
2. Store the year and month together in that column.
3. Group by year_month and calculate total sales.
4. Find the month with the highest total sales.
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")
df["date"] = pd.to_datetime(df["date"])

df["year_month"] = df["date"].dt.to_period("M")  # this creates new column in dataframe
print(df.columns)

print(df["year_month"])

total_sales = df.groupby("year_month")["sales"].sum()
print(total_sales)

print(total_sales.idxmax(), total_sales.max())
