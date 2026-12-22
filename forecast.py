import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. Load Data
df = pd.read_csv("inventory_data.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["product", "date"])

# 2. Feature Engineering (Simple & Effective)
df["day_of_week"] = df["date"].dt.day_of_week
df["lag_1"] = df.groupby("product")["sales"].shift(1)
df["rolling_7"] = df.groupby("product")["sales"].transform(lambda x: x.shift(1).rolling(7).mean())
df = df.dropna()

# 3. Train/Test Split (Last 7 days as test set)
cutoff_date = df["date"].max() - pd.Timedelta(days=7)
train = df[df["date"] <= cutoff_date]
test = df[df["date"] > cutoff_date]

features = ["day_of_week", "lag_1", "rolling_7", "unit_price"]

# 4. Train Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(train[features], train["sales"])

# 5. Evaluate (MAE)
preds = model.predict(test[features])
mae = mean_absolute_error(test["sales"], preds)
print(f"Model MAE (Avg daily error): {mae:.2f} units")

# 6. Summary: Next 7-Day Predicted Demand vs Current Stock
test = test.copy()
test["predicted_sales"] = preds.round()

summary = test.groupby(["product", "unit_price", "current_stock"], as_index=False)["predicted_sales"].sum()
summary = summary.rename(columns={"predicted_sales": "predicted_7day_demand"})
summary["reorder_qty"] = (summary["predicted_7day_demand"] - summary["current_stock"]).clip(lower=0)
summary["reorder_cost"] = summary["reorder_qty"] * summary["unit_price"]

print("\n--- Reorder Recommendation ---")
print(summary.to_string(index=False))