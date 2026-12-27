import pandas as pd

df = pd.read_csv("data/raw/train.csv")

print(df.head())
print(type(df))
print(type(df["sales"]))

"""
- df is a Pandas DataFrame.
- df["sales"] is a Pandas Series.

"""

print("Shape: ", df.shape)

print("Columns: ", df.columns)

print("Data types: ")
print(df.dtypes)

print("First 10 rows: ")
print(df.head(10))


"""
Operation	What it tells you:

df.shape	Number of rows and columns

df.columns	Column names

df.dtypes	Data type of each column

df.head()	First five rows by default

df.tail()	Last five rows by default

df.info()	Dataset structure and non-null counts

"""
