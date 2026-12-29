"""
This represents sales for three stores across three products.
sales = np.array([
    [120, 150, 90],
    [200, 180, 160],
    [100, 130, 140]
])

1. Calculate the average sales for each store.
2. Calculate the average sales for each product across all stores.
3. Find the maximum sales for each store.
4. Find the minimum sales for each product.
5. Calculate total sales for the entire array.
"""

import numpy as np

sales = np.array([[120, 150, 90], [200, 180, 160], [100, 130, 140]])

print(np.mean(sales, axis=1))

print(np.mean(sales, axis=0))

print(np.max(sales, axis=1))

print(np.min(sales, axis=0))

print(np.sum(sales))
