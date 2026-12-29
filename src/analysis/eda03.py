import pandas as pd
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/train.csv")
df["date"] = pd.to_datetime(df["date"])

# Monthly seasonality visualization
"""
calculate average sales for each calendar month, grouped by year.

1. Do all five years follow a similar shape?
2. Which month consistently has the highest average sales?
3. Which month consistently has the lowest average sales?
4. Are the lines moving upward over the years?
"""
monthly_yearly = (
    df.groupby([df["date"].dt.year, df["date"].dt.month])["sales"].mean().unstack()
)

monthly_yearly.columns = [
    pd.Timestamp(year=2000, month=m, day=1).strftime("%b")
    for m in monthly_yearly.columns
]

print(f"\n{monthly_yearly}")

# Plot monthly seasonality across years
plt.figure(figsize=(12, 6))

for year in monthly_yearly.index:
    plt.plot(monthly_yearly.columns, monthly_yearly.loc[year], marker="o", label=year)

plt.title("Monthly Sales Seasonality (2013-2017)")
plt.xlabel("Month")
plt.ylabel("Average Daily Sales")
plt.legend(title="Year")
plt.grid(True)
plt.tight_layout()

plt.savefig("reports/figures/monthly_seasonality.png", dpi=500, bbox_inches="tight")

plt.show()
plt.close()


# Build a heatmap
plt.figure(figsize=(12, 6))

plt.imshow(monthly_yearly.values, aspect="auto")

plt.xticks(range(len(monthly_yearly.columns)), monthly_yearly.columns)
plt.yticks(range(len(monthly_yearly.index)), monthly_yearly.index)

plt.colorbar(label="Average Daily Sales")

plt.title("Monthly Sales Heatmap (2013-2017)")
plt.xlabel("Month")
plt.ylabel("Year")

plt.tight_layout()

plt.savefig("reports/figures/monthly_sales_heatmap.png", dpi=500, bbox_inches="tight")
plt.show()
plt.close()
