import pandas as pd
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/train.csv")
df["date"] = pd.to_datetime(df["date"])

# Store-level total sales comparison
store_level_sales = df.groupby("store")["sales"].sum()

print(f"\n{store_level_sales}")

# Visualize the data
plt.figure(figsize=(12, 6))

plt.bar(store_level_sales.index, store_level_sales.values)

plt.title("Store Level Sales Comparison")
plt.xlabel("Store")
plt.ylabel("Total Sales")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

# Save the plot
plt.savefig("reports/figures/store_level_comparison.png", dpi=150, bbox_inches="tight")

plt.show()
plt.close()


# Average daily sales per store
"""
1. Does Store 2 still have the highest average?
2. Does Store 7 still have the lowest?
3. Why might average sales be more useful than total sales for comparing stores?
"""
average_store_level_sales = df.groupby("store")["sales"].mean()

print(f"\n{average_store_level_sales}")

# Visualize the data
plt.figure(figsize=(12, 6))

plt.bar(average_store_level_sales.index, average_store_level_sales.values)

plt.title("Average Store Level Sales Comparison")
plt.xlabel("Store")
plt.ylabel("Average Sales")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

# Save the plot
plt.savefig(
    "reports/figures/average_store_level_sales_comparison.png",
    dpi=150,
    bbox_inches="tight",
)

plt.show()
plt.close()


# Compare store consistency
"""
1. Which store has the highest standard deviation?
2. Which has the lowest?
3. Does the store with the highest average sales also have the highest standard deviation?
"""
store_std = df.groupby("store")["sales"].std()

print(f"\n{store_std}")

# Visualize the data
plt.figure(figsize=(12, 6))

plt.bar(store_std.index, store_std.values)

plt.title("Sales Variability by Store")
plt.xlabel("Store")
plt.ylabel("Standard Deviation of Daily Sales")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

# Save the data
plt.savefig("reports/figures/store_sales_variability.png", dpi=150, bbox_inches="tight")

plt.show()
plt.close()
"""
higher standard deviation doesn't necessarily mean a store is less consistent relative to its sales volume
so we need to check cv 
"""


# Compare relative variability
store_stats = df.groupby("store")["sales"].agg(["mean", "std"])

store_stats["cv"] = store_stats["std"] / store_stats["mean"]

print(f"\n{store_stats.sort_values('cv', ascending=False)}")

# Visualize the data
plt.figure(figsize=(10, 5))

plt.bar(store_stats.index, store_stats["cv"])

plt.title("Coefficient of Variation by Store")
plt.xlabel("Store")
plt.ylabel("Coefficient of Variation")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("reports/figures/store_cv_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
"""
- Highest CV: Store 7 (~0.514)
- Lowest CV: Store 2 (~0.501)
So despite Store 2 having the highest absolute standard deviation, Store 7 has the highest relative variability.
"""
