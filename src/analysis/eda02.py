import pandas as pd
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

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


# Visualize it with Matplotlib
plt.figure(figsize=(14, 5))

plt.plot(monthly_trend.index, monthly_trend.values)

plt.title("Monthly Retail Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.grid(True)

plt.tight_layout()

"""
Save the plot
"""
plt.savefig("reports/figures/monthly_sales_trend.png", dpi=500, bbox_inches="tight")

"""
Display the plot
"""
plt.show()
plt.close()
