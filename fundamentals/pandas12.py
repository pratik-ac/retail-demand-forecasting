"""
Find the most seasonal store

Which store has the biggest difference between its highest-sales month and lowest-sales month?

1. Calculate total sales for each store in each month.
2. Find the highest monthly sales for each store.
3. Find the lowest monthly sales for each store.
4. Calculate the difference between them.
5. Identify the store with the largest difference.
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")

df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.month

total_sale = df.groupby(["store", "month"])["sales"].sum()
each_store_sale = total_sale.groupby(level="store")

hidx = each_store_sale.idxmax()
highest_sales = each_store_sale.max()
lidx = each_store_sale.idxmin()
lowest_sales = each_store_sale.min()

summary = pd.DataFrame(
    {
        "store": hidx.index,
        "highest month": [pair[1] for pair in hidx],
        "highest monthly sales": highest_sales.values,
        "lowest month": [pair[1] for pair in lidx],
        "lowest monthly sales": lowest_sales.values,
        "differences": highest_sales.values - lowest_sales.values,
    }
)

print(summary.to_string(index=False))

idx = summary["differences"].idxmax()
store_id = summary.loc[idx, "store"]
print(f"The store with largest differences is: {store_id}")
