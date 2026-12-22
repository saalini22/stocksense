import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

REQUIRED_COLS = ["date", "product", "sales", "unit_price", "current_stock"]
REQUIRED_SET = set(REQUIRED_COLS)
FEATURES = ["day_of_week", "lag_1", "rolling_7", "unit_price"]


def prepare_inventory_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError("No data rows provided.")

    missing = REQUIRED_SET - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    cleaned = df[REQUIRED_COLS].copy()
    cleaned["product"] = cleaned["product"].astype(str).str.strip()
    cleaned = cleaned[cleaned["product"] != ""]
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["sales"] = pd.to_numeric(cleaned["sales"], errors="coerce")
    cleaned["unit_price"] = pd.to_numeric(cleaned["unit_price"], errors="coerce")
    cleaned["current_stock"] = pd.to_numeric(cleaned["current_stock"], errors="coerce")
    cleaned = cleaned.dropna(subset=["date", "sales", "unit_price", "current_stock"])

    if cleaned.empty:
        raise ValueError("Valid rows not found. Check date, sales, unit_price, and current_stock.")

    return cleaned.sort_values(["product", "date"]).reset_index(drop=True)


def run_forecast(df: pd.DataFrame) -> tuple[float, pd.DataFrame, str]:
    cleaned = prepare_inventory_df(df)

    featured = cleaned.copy()
    featured["day_of_week"] = featured["date"].dt.day_of_week
    featured["lag_1"] = featured.groupby("product")["sales"].shift(1)
    featured["rolling_7"] = featured.groupby("product")["sales"].transform(
        lambda x: x.shift(1).rolling(7, min_periods=1).mean()
    )

    latest_meta = (
        featured.groupby("product", as_index=False)
        .agg(unit_price=("unit_price", "last"), current_stock=("current_stock", "last"))
    )

    trainable = featured.dropna(subset=["lag_1", "rolling_7"]).copy()

    if len(trainable) < 5 or cleaned["product"].nunique() == 0:
        avg_daily = cleaned.groupby("product", as_index=False)["sales"].mean()
        avg_daily["predicted_7day_demand"] = np.clip((avg_daily["sales"] * 7).round(), 0, None)
        summary = latest_meta.merge(
            avg_daily[["product", "predicted_7day_demand"]], on="product", how="left"
        )
        mae = 0.0
        mode = "fallback_avg"
    else:
        cutoff_date = trainable["date"].max() - pd.Timedelta(days=7)
        train = trainable[trainable["date"] <= cutoff_date]
        test = trainable[trainable["date"] > cutoff_date].copy()

        if train.empty or test.empty:
            split_idx = max(1, int(len(trainable) * 0.8))
            train = trainable.iloc[:split_idx]
            test = trainable.iloc[split_idx:].copy()

        if test.empty:
            test = trainable.tail(1).copy()

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(train[FEATURES], train["sales"])

        preds = model.predict(test[FEATURES])
        mae = float(mean_absolute_error(test["sales"], preds))
        test["predicted_sales"] = np.clip(np.round(preds), 0, None)

        pred_summary = test.groupby("product", as_index=False)["predicted_sales"].sum()
        pred_summary = pred_summary.rename(columns={"predicted_sales": "predicted_7day_demand"})
        summary = latest_meta.merge(pred_summary, on="product", how="left")
        summary["predicted_7day_demand"] = summary["predicted_7day_demand"].fillna(0)
        mode = "random_forest"

    summary["reorder_qty"] = (
        summary["predicted_7day_demand"] - summary["current_stock"]
    ).clip(lower=0)
    summary["reorder_cost"] = summary["reorder_qty"] * summary["unit_price"]

    safe_price = summary["unit_price"].replace(0, np.nan)
    ratio = summary["predicted_7day_demand"] / safe_price
    priority = np.where(summary["reorder_cost"] > 0, ratio, 0.0)
    summary["priority_score"] = np.nan_to_num(priority, nan=0.0, posinf=0.0, neginf=0.0)

    return mae, summary, mode


if __name__ == "__main__":
    raw_df = pd.read_csv("inventory_data.csv")
    mae, summary, mode = run_forecast(raw_df)
    print(f"Forecast mode: {mode}")
    print(f"Model MAE (Avg daily error): {mae:.2f} units")
    print("\n--- Reorder Recommendation ---")
    print(summary.to_string(index=False))
