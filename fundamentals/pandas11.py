"""
Business question: Which store has the most consistent daily sales?

For each store:

1. Calculate the standard deviation of daily sales.
2. Find the store with the lowest standard deviation.
3. Display the store ID and its standard deviation.
"""

import pandas as pd

df = pd.read_csv("data/raw/train.csv")

sd = df.groupby(["store"])["sales"].std()

idx = sd.idxmin()
lowest_std_deviation = sd.min()

summary = pd.DataFrame({"store": sd.index, "standard deviation": sd.values})

print(summary.to_string(index=False))
print(f"Store {idx} has lowsest standard deviation of {lowest_std_deviation}")
