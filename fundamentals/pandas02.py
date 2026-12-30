"""
Exercise A — DataFrame inspection

1. Load train.csv.
2. Print the first 10 rows.
3. Print the last 5 rows.
4. Print the shape.
5. Print all column names.

"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")

print(df.head(10))

print(df.tail())

print(df.shape)

print(df.columns)
