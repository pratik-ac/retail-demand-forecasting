"""
DataFrame:
A DataFrame is a two-dimensional table consisting of rows and columns.

"""

import pandas as pd

data = {"store": [1, 1, 1, 2], "item": [1, 2, 3, 1], "sales": [13, 11, 14, 20]}

df = pd.DataFrame(data)

print(df)

"""
A DataFrame is essentially a collection of Series sharing the same row index.

"""

print(df["sales"])  # This returns a Series containing the sales column.
