"""
Filtering NumPy arrays
sales = np.array([120, 150, 90, 200, 180])

1. Print all sales greater than 150.
2. Print all sales less than 150.
3. Find how many products have sales greater than or equal to 150.
4. Increase only sales below 150 by 20%.
5. Calculate the average of sales greater than 150.
"""

import numpy as np

sales = np.array([120, 150, 90, 200, 180])

filter_sales = sales > 150
new_sales = sales[filter_sales]
print(filter_sales)
print(new_sales)


filter_sales = sales < 150
new_sales = sales[filter_sales]
print(filter_sales)
print(new_sales)


filter_sales = sales >= 150  # OR  num_products = np.sum(sales >= 150)
new_sales = sales[filter_sales]
num_products = new_sales.size
print(num_products)


filter_sales = sales < 150
new_sales = sales[filter_sales]
print(new_sales * 1.20)
"""
this calculates the increased values but doesn't modify the original array.

If you want to update the original array, use:

sales[sales < 150] *= 1.20
print(sales)
"""

filter_sales = sales >= 150
new_sales = sales[filter_sales]
print(np.mean(new_sales))
