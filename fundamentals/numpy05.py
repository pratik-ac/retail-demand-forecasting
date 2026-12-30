"""
let's learn how to access individual elements and select parts of an array.
sales = np.array([120, 150, 90, 200, 180])

Exercise 1: Print the first element.

Exercise 2: Print the last element.

Exercise 3: Print the first three elements.

Exercise 4: Print the last two elements.

Exercise 5: Change the second element from 150 to 300, then print the array.
"""

import numpy as np

sales = np.array([120, 150, 90, 200, 180])

print(sales[0])
print(sales[4])
print(sales[:3])
print(sales[3:])
sales[1] = 300
print(sales)
