import pandas as pd

df = pd.read_csv("data/raw/train.csv")
df["date"] = pd.to_datetime(df["date"])

# Investigate weekly seasonality
"""
1. Which weekday has the highest average sales?
2. Which has the lowest?
3. Do you think weekday could be a useful feature for our forecasting model? Why?
"""
df["day_of_week"] = df["date"].dt.day_name()

weekly_sales = df.groupby("day_of_week")["sales"].mean().sort_values(ascending=False)

print(f"{weekly_sales}")


# Investigate weekly patterns by year
"""
1. Is Sunday consistently the highest across all five years?
2. Is Monday consistently the lowest?
3. Does the weekly pattern remain relatively stable over time?
"""
weekly_yearly = (
    df.groupby([df["date"].dt.year, df["date"].dt.day_name()])["sales"].mean().unstack()
)
print(f"\n{weekly_yearly.round(2)}")


# Investigate the relationship between sales and time
"""
- set_index("date") makes date the DataFrame index.
- resample("ME") groups observations into calendar months, using month-end timestamps.
- sum() calculates total sales for each month.
"""
monthly_trend = df.set_index("date")["sales"].resample("ME").sum()

print(f"\n{monthly_trend.head(15)}")
