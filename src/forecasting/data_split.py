"""
Time based data splitting
"""

# Load and inspect the data
import pandas as pd

df = pd.read_csv("data/raw/train.csv")
df["date"] = pd.to_datetime(df["date"])

dates = sorted(df["date"].unique())

print(f"Total unique dates: {len(dates)}")


"""
- Training: first 70% of dates.
- Validation: next 15%.
- Testing: final 15%.
"""
train_end = int(len(dates) * 0.70)
val_end = int(len(dates) * 0.85)

training_dates = dates[:train_end]
print(f"\nTotal training dates: {len(training_dates)}")

validation_dates = dates[train_end:val_end]
print(f"Total validation dates: {len(validation_dates)}")

testing_dates = dates[val_end:]
print(f"Total testing dates: {len(testing_dates)}")

print(f"\nTraining: {training_dates[0]} to {training_dates[-1]}")
print(f"Validation: {validation_dates[0]} to {validation_dates[-1]}")
print(f"Testing: {testing_dates[0]} to {testing_dates[-1]}")


# Split the DataFrame
train_df = df[df["date"].isin(training_dates)]
validation_df = df[df["date"].isin(validation_dates)]
test_df = df[df["date"].isin(testing_dates)]

print(f"\nTraining dim: {train_df.shape}")
print(f"Validation dim: {validation_df.shape}")
print(f"Testing dim: {test_df.shape}")


# Verify there is no temporal overlap
assert train_df["date"].max() < validation_df["date"].min()
assert validation_df["date"].max() < test_df["date"].min()
assert len(train_df) + len(validation_df) + len(test_df) == len(df)

print(f"\nAll split checks passed!")


# Seasonal Naive Forecast (one store-item combination)
sample = train_df[(train_df["store"] == 1) & (train_df["item"] == 1)].copy()

sample = sample.sort_values("date")

print(f"\n{sample.tail(10)}")

sample["forecast"] = sample["sales"].shift(7)
print(f"\n{sample.tail(10)}")
print(f"\n{sample.head(10)}")
"""
- shift(7) moves the sales values down by seven rows.
- Each date receives the sales value from seven rows earlier.
- The first seven rows have no previous-week value, so they'll contain NaN
"""


# Calculate forecast error
sample["error"] = sample["sales"] - sample["forecast"]

print(f"\n{sample.tail(10)}")
"""
If the actual sales are 42 and the forecast is 31, what is the forecast error? Is a positive error an overprediction or an underprediction?
- since it is positive its underprediction
"""


# Measure overall error
valid = sample.dropna(subset=["forecast"])

mae = valid["error"].abs().mean()

print(f"\nMAE: {mae}")


# Calculate MAE for all 500 store-item combinations
train_df = train_df.sort_values(["store", "item", "date"])

train_df["forecast"] = train_df.groupby(["store", "item"])["sales"].shift(7)

print(f"\n{train_df.head(10)}")


# Calculate MAE across all combinations
valid = train_df.dropna(subset=["forecast"])

valid["error"] = valid["sales"] - valid["forecast"]

mae = valid["error"].abs().mean()

print(f"\nOverall Seasonal Naive MAE: {mae}")


# Evaluate MAE on validation set
"""
Validation forecast needs historical sales from the training period,
so we combine training and validation DataFrames.
"""

combined_df = pd.concat([train_df, validation_df])

combined_df = combined_df.sort_values(["store", "item", "date"])


# 1. Seasonal Naive Forecasting (previous week's sales)
combined_df["forecast"] = combined_df.groupby(["store", "item"])["sales"].shift(7)


# 2. Naive Forecasting (previous day's sales)
combined_df["naive_forecast"] = combined_df.groupby(["store", "item"])["sales"].shift(1)


# 3. Inspect forecasts
print(
    f"\n{combined_df[(combined_df['store'] == 1) & (combined_df['item'] == 1)].tail(10)}"
)

sample_combined = combined_df[
    (combined_df["store"] == 1) & (combined_df["item"] == 1)
].sort_values("date")

print(f"\n{sample_combined.iloc[1275:1285]}")


# 4. Create validation DataFrame (after creating both forecasts)
validation_forecasts = combined_df[combined_df["date"].isin(validation_dates)].copy()


# 5. Calculate Seasonal Naive MAE
validation_forecasts["seasonal_error"] = (
    validation_forecasts["sales"] - validation_forecasts["forecast"]
)

seasonal_mae = validation_forecasts["seasonal_error"].abs().mean()

print(f"\nValidation Seasonal Naive MAE: {seasonal_mae}")


# 6. Calculate Naive MAE
validation_forecasts["naive_error"] = (
    validation_forecasts["sales"] - validation_forecasts["naive_forecast"]
)

naive_mae = validation_forecasts["naive_error"].abs().mean()

print(f"\nValidation Naive MAE: {naive_mae}")
