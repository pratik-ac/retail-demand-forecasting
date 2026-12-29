"""
Pandas is a Python library for working with structured data.

Think of it this way:
- NumPy works primarily with numerical arrays.
- Pandas works with labelled, tabular data (rows and columns).

Pandas has two important data structures.
1. Series
2. Dataframe

"""

"""
Series:
A Series is a one-dimensional labelled array.

"""

import pandas as pd

sales = pd.Series([13, 11, 14, 13, 10])

print(sales)
"""
Unlike a basic NumPy array, Pandas Series displays an index alongside each value.

"""

# You can access elements like this
print(sales[0])
print(sales[2])
