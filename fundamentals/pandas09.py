"""
A small real-world challenge

Your manager asks:

"Which store generated the highest total revenue, and what was its average daily sales?"

1. Calculate total sales for each store.
2. Identify the store with the highest total sales.
3. Calculate that store's average daily sales.
4. Print the store ID, total sales, and average daily sales.
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")

total_sale = df.groupby(["store"])["sales"].sum()
print("Total sales =\n", total_sale)

print("Stores with highest total sales =\n", total_sale.idxmax(), total_sale.max())

average_sales = df.groupby(["store"])["sales"].mean()
print("Stores average daily sales =\n", average_sales)

print("Store ID of highest total revenue:", total_sale.idxmax())
print("Highest total revenue:", total_sale[total_sale.idxmax()])
print("Its average daily sales:", average_sales[total_sale.idxmax()])
