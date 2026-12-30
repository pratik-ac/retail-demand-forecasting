"""
Find the best-performing item in each store.

Your manager asks:
"For every store, which item generated the highest total sales?"

1. Group by store and item.
2. Calculate total sales for each combination.
3. Identify the item with the highest total sales within each store.
4. Display the store ID, item ID, and total sales.
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")

total_sale = df.groupby(["store", "item"])["sales"].sum()
best_sale = total_sale.groupby(level="store")

idx = best_sale.idxmax()  # Series: index=store, values=(store, item)
highest_sales = best_sale.max()  # Series: index=store, values=max sales

summary = pd.DataFrame(
    {
        "store": idx.index,
        "item": [pair[1] for pair in idx],
        "highest_total_sales": highest_sales.values,
    }
)

print(summary.to_string(index=False))
