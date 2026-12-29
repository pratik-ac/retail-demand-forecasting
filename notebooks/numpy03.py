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

import numpy as np

numbers = np.array([120, 150, 90, 200, 180])
print(numbers)

total_sales = np.sum(numbers)

print(total_sales)

print(total_sales / 5)

a = 0
for x in numbers:
    if a < x:
        a = x
print(a)

for y in numbers:
    if a > y:
        a = y
print(a)

print(numbers + ((numbers) * 10 / 100))

print(numbers.ndim)
print(numbers.shape)
