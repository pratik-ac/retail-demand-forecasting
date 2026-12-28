"""
Sales distribution analysis

This is important because we need to understand:
- How frequently products sell.
- Whether sales have extreme values.
- Whether the distribution is skewed.
- Whether different stores or items behave differently.
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")
df["date"] = pd.to_datetime(df["date"])

# Investigate Zero Sales
zero_sales = df[df["sales"] == 0]

print(f"Zero sales records: {len(zero_sales)}")
print(f"Percentage of zero sales records: {len(zero_sales) / len(df) * 100}")

# Investigate Sales distribution
print(f"\n{df['sales'].describe()}")

print(f"\nMedian: {df['sales'].median()}")
print(f"Variance: {df['sales'].var()}")

# Sales frequency
print(f"\n{df['sales'].value_counts().sort_index()}")

print(f"\nMost frequent sales quantity: {df['sales'].value_counts().idxmax()}")
print(f"Most frequent sales frequency: {df['sales'].value_counts().max()}")

# Understand sales over time
# Total sales by year
yearly_sales = df.groupby(df["date"].dt.year)["sales"].sum()
print(f"\n{yearly_sales}")
"""
- Total recorded sales increased every year.
- 2013 had the lowest total sales.
- 2017 had the highest total sales.
- The increase isn't necessarily evidence of stronger demand alone. We should also consider whether the dataset has the same number of observations each year (2016 was a leap year).
"""

# Average sales by month
"""
1. Which month has the highest average sales?
2. Which month has the lowest?
3. Do you notice any possible seasonal pattern?
"""
monthly_sales = df.groupby(df["date"].dt.month)["sales"].mean()
print(f"\n{monthly_sales}")

print(f"\nHighest monthly sales: {monthly_sales.idxmax()}")
print(f"Lowest monthly sales: {monthly_sales.idxmin()}")


# Monthly seasonality by year
"""
1. Does July have consistently high sales across all five years?
2. Does January consistently have low sales?
3. Does the seasonal pattern repeat every year, or does it change?
"""
monthly_yearly_sales = (
    df.groupby([df["date"].dt.year, df["date"].dt.month])["sales"].mean().unstack()
)

print(f"\n{monthly_yearly_sales.round(2)}")


# Store-level demand analysis
"""
1. Which store has the highest total sales?
2. Which store has the highest average sales?
3. Which store has the most variable sales (std)?
4. Does the store with the highest total sales also have the highest average sales?
"""
stores_sales = df.groupby(["store"])["sales"].agg(["sum", "mean", "std", "min", "max"])

print(f"\n{stores_sales.round(2)}")


# Relative variability
"""
1. Which store has the highest CV?
2. Which store has the lowest CV?
3. Why might CV be more useful than standard deviation when comparing stores with different average sales?
"""
stores_sales["cv"] = stores_sales["std"] / stores_sales["mean"]

print(f"\n{stores_sales[['mean', 'std', 'cv']].round(3)}")


# Item-level demand analysis
"""
1. Which item has the highest total sales?
2. Which item has the lowest total sales?
3. Does the item with the highest total sales also have the highest average sales?
"""
item_sales = df.groupby(["item"])["sales"].agg(["sum", "mean", "std"])

print(f"\n{item_sales.sort_values('sum', ascending=False).head(10)}")
print(f"\n{item_sales.sort_values('sum').head(10)}")

print(f"\nHighest average: {item_sales['mean'].idxmax(), item_sales['mean'].max()}")
print(f"Lowest average: {item_sales['mean'].idxmin(), item_sales['mean'].min()}")


# Store-item combinations
"""
1. Which store-item combination has the highest total sales?
2. Does Item 15 appear in the top 10?
3. What does this tell you about analyzing products globally versus analyzing them separately for each store?
"""
store_item_sales = df.groupby(["store", "item"])["sales"].sum().reset_index()

print(f"\n{store_item_sales.sort_values('sales', ascending=False).head(10)}")


# Check whether demand differs by store for the same item
"""
1. Which store has the highest average daily sales for Item 15?
2. Which store has the lowest?
3. Does the same item have different demand across stores?
"""
item_15 = df[df["item"] == 15]

item_15_store_sales = (
    item_15.groupby("store")["sales"].mean().sort_values(ascending=False)
)

print(f"\n{item_15_store_sales}")

"""
What we have found so far 

Analysis	            Finding

Data quality	        No missing values or duplicate records detected
Overall trend	        Yearly sales increased from 2013 to 2017
Seasonality	            July consistently has the highest average sales
Store analysis	        Store 2 has the highest total sales
Item analysis	        Item 15 has the highest total sales
Store-item analysis	    Store 2 + Item 28 has the highest total sales
Store-specific demand	Item 15 performs differently across stores

"""


# Check whether sales are trending upward for individual items
"""
1. Does Item 15's average daily sales increase every year?
2. Is the increase consistent or does it fluctuate?
3. Why might this information matter when forecasting future demand?
"""
item_15_yearly = df[df["item"] == 15].groupby(df["date"].dt.year)["sales"].mean()

print(f"\n{item_15_yearly}")
"""
If we only look at its historical average:

    {Average sales} = 88.03

We might predict approximately 88 units per day.

But notice something: its average sales increased from 73.30 in 2013 to 99.06 in 2017.

Using the historical average alone ignores that upward trend.

A forecasting model should learn from historical patterns, including:
- Trend: Is demand generally increasing or decreasing?
- Seasonality: Are certain months consistently stronger?
- Store effects: Does the same item sell differently across stores?
- Recent behavior: Are sales changing in the latest observations?
That's why EDA matters. It helps us identify what information our model needs.
"""


# Compare all five years for one store-item pair
"""
1. Does Store 2, Item 28 also have an upward trend?
2. Is its trend similar to Item 15 overall?
3. Why might forecasting individual store-item combinations be more useful than predicting total store sales?
"""
store_2_item_28 = df[(df["store"] == 2) & (df["item"] == 28)]

yearlyy_sales = store_2_item_28.groupby(df["date"].dt.year)["sales"].mean()

print(f"\n{yearlyy_sales}")
