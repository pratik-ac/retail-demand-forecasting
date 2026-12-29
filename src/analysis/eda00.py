"""
Exploratory Data Analysis

Investigate these questions:

1. How many rows and columns does the dataset contain?
2. What are the data types of all four columns?
3. What are the minimum and maximum dates?
4. What are the minimum and maximum sales?
5. What is the average daily sales value per row?
6. Does df.describe() reveal anything unusual?
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")
df["date"] = pd.to_datetime(df["date"])

# 1. Inspect first and last records
print("FIRST 5 ROWS")
print(df.head())

print("\nLAST 5 ROWS")
print(df.tail())

# 2. Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# 3. Column information
print("\nDATA TYPES")
print(df.dtypes)

print("\nDATASET INFO")
df.info()

# 4. Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

"""
Data quality investigation

1. Why might zero sales be valid data rather than an error?
2. Why would duplicate (date, store, item) combinations be a problem for forecasting?
3. Why is converting dates to datetime important for time-series analysis?
"""
# Missing value
print(f"\n{df.isnull().sum()}")

# Duplicate rows
print(f"\n{df.duplicated().sum()}")

# Unique values
# Find:
# - Number of unique stores
# - Number of unique items
# - Number of unique dates
print(f"\nUnique stores: {df['store'].nunique()}")
print(f"Unique items: {df['item'].nunique()}")
print(f"Unique dates: {df['date'].nunique()}")

# Sales validity
# Check whether any sales values are negative
neg_sales = df[df["sales"] < 0]

print(f"\nHas negative sales: {not neg_sales.empty}")
print(f"Count of negative sales rows: {len(neg_sales)}")

# Date coverage
# Check whether every date in the dataset appears the same number of times
daily_counts = df.groupby("date").size()
print(f"\n{daily_counts}")

print("\nMinimum rows per date:", daily_counts.min())
print("Maximum rows per date:", daily_counts.max())

incomplete_dates = daily_counts[daily_counts != 500]
print(incomplete_dates)

duplicate_combinations = df.duplicated(subset=["date", "store", "item"])

print("\nDuplicate store-item-date combinations:", duplicate_combinations.sum())


"""
IN CASE OF IN NEED OF DATA CLEANING 

1. Missing values (NaN)
Suppose our dataset looked like this:

date	store	item	sales
2013-01-01	1	1	13
2013-01-02	1	1	NaN
2013-01-03	1	1	14
The sales value for the second day is missing.
What should we do?
It depends on which column contains missing values.

Column	Possible treatment
date	Investigate or remove invalid records; don't casually invent dates
store	Investigate; store identity is essential
item	Investigate; item identity is essential
sales	Consider imputation or retaining as unknown, depending on context
For missing sales, possible strategies include:

A. Remove the row
df = df.dropna(subset=["sales"])


Use this only when removing the observation is justified. It can be harmful in time-series data because you lose a date's observation.

B. Replace with the mean
df["sales"] = df["sales"].fillna(df["sales"].mean())


This is easy, but generally not my first choice for retail forecasting. It ignores store, item, and time patterns.

C. Replace using historical information

For example, use the previous day's sales for the same store and item:
df = df.sort_values(["store", "item", "date"])

df["sales"] = (
    df.groupby(["store", "item"])["sales"]
      .transform(lambda x: x.ffill())
)


This is forward filling. It assumes the previous observed value is a reasonable substitute.

However, it can be misleading if sales change rapidly. We should also avoid filling from future observations when building a forecasting dataset.

Important: A missing sales value is not the same as zero sales. Never automatically replace all missing sales with zero.

2. Duplicate values
There are two different types of duplicates.
A. Completely duplicated rows
Example:
date	store	item	sales
2013-01-01	1	1	13
2013-01-01	1	1	13
These are identical records.

Check:
df.duplicated().sum()


Remove exact duplicates if you've confirmed they are accidental:
df = df.drop_duplicates()


B. Duplicate business keys
Consider:
date	store	item	sales
2013-01-01	1	1	13
2013-01-01	1	1	15
These aren't identical rows, but both represent the same store, item, and date.

Check:
df.duplicated(
    subset=["date", "store", "item"]
).sum()


Don't immediately delete these!

Possible explanations:
- The source accidentally duplicated a record.
- Sales were recorded in multiple transactions.
- The dataset contains multiple batches that need combining.
If they represent separate transactions, aggregation may be appropriate:
df = (
    df.groupby(["date", "store", "item"], as_index=False)
      ["sales"].sum()
)


But only do this after confirming that the rows represent separate sales transactions rather than accidental duplication.

3. What about negative sales?
Our current dataset has none, but imagine this:
date        store   item   sales
2013-01-01  1       1      -5


Negative sales could represent returns or corrections.

Don't automatically delete them. First investigate the business meaning.

If returns are legitimate, they may need to be included in net sales or modeled separately.

"""
