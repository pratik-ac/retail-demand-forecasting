"""
NumPy arrays with multiple dimensions
sales = np.array([
    [120, 150, 90],
    [200, 180, 160],
    [100, 130, 140]
])

1. Print the shape and dimensions of this array.
2. Print all sales from the first store.
3. Print sales of the second product across all stores.
4. Print the value 180.
5. Calculate the total sales of the first store.
6. Calculate total sales for each store.
"""

import numpy as np

sales = np.array([[120, 150, 90], [200, 180, 160], [100, 130, 140]])

print(sales.ndim)
print(sales.shape)

print(sales[0])

print(sales[0:3, 1])  # OR  print(sales[:, 1])

print(sales[1, 1])

print(np.sum(sales[0]))

print(np.sum(sales, axis=1))  # It calculates the sum across each row

print(np.sum(sales, axis=0))  # It calculates the sum down each column
