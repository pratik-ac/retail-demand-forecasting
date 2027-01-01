"""
Time based data splitting
"""

# Load and inspect the data
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error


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


# Inspect original DataFrame
df = df.sort_values(["store", "item", "date"])

sample = df[(df["store"] == 1) & (df["item"] == 1)].copy()

print(f"\n{sample.head(10)}")


# Create first feature: lag_1
sample["lag_1"] = sample["sales"].shift(1)

print(f"\n{sample.head(10)}")


# Create lag_7
sample["lag_7"] = sample["sales"].shift(7)

print(f"\n{sample.head(12)}")


# Create lag_14 and lag_28
sample["lag_14"] = sample["sales"].shift(14)
sample["lag_28"] = sample["sales"].shift(28)

print(f"\n{sample.head(35)}")


# Rolling averages
"""
Lag features give us sales from specific previous days. Rolling averages give us a broader picture of recent demand.
"""
sample["rolling_mean_7"] = sample["sales"].shift(1).rolling(window=7).mean()

print(f"\n{sample.head(12)}")

sample["rolling_mean_28"] = sample["sales"].shift(1).rolling(window=28).mean()

print(f"\n{sample.head(35)}")


# Calendar features
sample["day_of_week"] = sample["date"].dt.dayofweek

print(f"\n{sample[['date', 'sales', 'day_of_week']].head(10)}")

# Create the month feature
sample["month"] = sample["date"].dt.month

print(f"\n{sample[['date', 'sales', 'day_of_week', 'month']].head(15)}")

# Add year
sample["year"] = sample["date"].dt.year

print(f"\n{sample[['date', 'sales', 'day_of_week', 'month', 'year']].head(10)}")


# Apply feature engineering to the full dataset(500 store-item combinations)
df = df.sort_values(["store", "item", "date"]).copy()

df["lag_1"] = df.groupby(["store", "item"])["sales"].shift(1)

df["lag_7"] = df.groupby(["store", "item"])["sales"].shift(7)

df["lag_14"] = df.groupby(["store", "item"])["sales"].shift(14)

df["lag_28"] = df.groupby(["store", "item"])["sales"].shift(28)

sample_full = df[(df["store"] == 1) & (df["item"] == 1)]

print(f"\n{sample_full.head(35)}")


# Rolling averages for all combinations
"""
7-day rolling average
"""
df["rolling_mean_7"] = df.groupby(["store", "item"])["sales"].transform(
    lambda x: x.shift(1).rolling(window=7).mean()
)

"""
28-day rolling average
"""
df["rolling_mean_28"] = df.groupby(["store", "item"])["sales"].transform(
    lambda x: x.shift(1).rolling(window=28).mean()
)
"""
1. shift(1) excludes the current day's sales.
2. rolling(7) or rolling(28) selects previous observations.
3. .mean() calculates their average.
4. transform() aligns the results back to the original rows.
"""

sample_full = df[(df["store"] == 1) & (df["item"] == 1)]

print(f"\n{sample_full.head(35)}")


# Add calendar features to the full dataset
df["day_of_week"] = df["date"].dt.dayofweek
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year

sample_full = df[(df["store"] == 1) & (df["item"] == 1)]

print(f"\n{sample_full.head(35)}")

# Check missing values
print(f"\n{df.isnull().sum()}")


# Remove rows without sufficient history
df = df.dropna().copy()

print(f"\nShape after removing missing values: {df.shape}")
print(f"{df.isnull().sum()}")


# Recreate the train, validation, and test DataFrames
train_df = df[df["date"].isin(training_dates)].copy()
validation_df = df[df["date"].isin(validation_dates)].copy()
test_df = df[df["date"].isin(testing_dates)].copy()

print(f"\nTrain: {train_df.shape}")
print(f"Validation: {validation_df.shape}")
print(f"Test: {test_df.shape}")


# Prepare features (X) and target (y) for model
# Features used by the model
feature_columns = [
    "store",
    "item",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "day_of_week",
    "month",
    "year",
]
# Separate features (X) and target (y)
x_train = train_df[feature_columns]
y_train = train_df["sales"]

x_val = validation_df[feature_columns]
y_val = validation_df["sales"]

x_test = test_df[feature_columns]
y_test = test_df["sales"]
# Inspect dimensions
print(f"\nX_train: {x_train.shape}")
print(f"Y_train: {y_train.shape}")

print(f"\nX_val: {x_val.shape}")
print(f"Y_val: {y_val.shape}")

print(f"\nX_test: {x_test.shape}")
print(f"Y_test: {y_test.shape}")


"""
Create and train the model (HistGradientBoostingRegressor)

- max_iter=100: the model builds 100 boosting iterations (trees).
- learning_rate=0.1: controls how much each iteration contributes to the model.
"""
# Initialize model
model = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, random_state=42)

# Train model
model.fit(x_train, y_train)

print(f"\nModel training completed!")


# Make predictions and calculate MAE
# Predict validation sales
y_pred = model.predict(x_val)

# Calculate validation MAE
model_mae = mean_absolute_error(y_val, y_pred)

print(f"\nModel Validation MAE: {model_mae:.4f}")

# Inspect prediction errors by store
validation_results = validation_df[["store", "item", "date", "sales"]].copy()

validation_results["prediction"] = y_pred

validation_results["absolute_error"] = (
    validation_results["sales"] - validation_results["prediction"]
).abs()

store_mae = validation_results.groupby("store")["absolute_error"].mean()

print(f"\nMAE by store: {store_mae}")

# Evaluate performance by item
item_mae = (
    validation_results.groupby("item")["absolute_error"]
    .mean()
    .sort_values(ascending=False)
)

print(f"\nTop 10 hardest items to predict: {item_mae.head(10)}")
print(f"\nTop 10 easiest items to predict: {item_mae.tail(10)}")


# Investigate whether sales volume explains the difference
item_performance = validation_results.groupby("item").agg(
    average_sales=("sales", "mean"), mae=("absolute_error", "mean")
)

item_performance["relative_error"] = (
    item_performance["mae"] / item_performance["average_sales"]
) * 100

print("\nHardest items:")
print(item_performance.sort_values("mae", ascending=False).head(10))

print("\nEasiest items:")
print(item_performance.sort_values("mae").head(10))


# Compare relative error across all items
print(f"\nAverage item relative error: {item_performance['relative_error'].mean()}")

print(f"\nMedian item relative error: {item_performance['relative_error'].median()}")
