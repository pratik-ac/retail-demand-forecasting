"""
Exercise A: Create a NumPy array containing the sales of five products

Exercise B: Calculate:
- Total sales.
- Average sales.
- Maximum sales.
- Minimum sales.
Exercise C: Increase every product's sales by 10%.

Exercise D: Find the shape and number of dimensions of your array
"""

# This is easier version

import numpy as np

numbers = np.array([120, 150, 90, 200, 180])

# Statistics
print("Total: ", np.sum(numbers))
print("Average: ", np.mean(numbers))
print("Maximum: ", np.max(numbers))
print("Minimum: ", np.min(numbers))

# Increase sale by 10%
increased_sales = numbers * 1.10
print("Increased sales: ", increased_sales)

# Array infromation
print("Dimensions: ", numbers.ndim)
print("Shape: ", numbers.shape)
