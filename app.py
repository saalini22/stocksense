import io
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="StockSense", page_icon="📦", layout="wide")
st.title("📦 StockSense — Inventory Demand & Budget Optimizer")

REQUIRED_COLS = {"date", "product", "sales", "unit_price", "current_stock"}

uploaded_file = st.sidebar.file_uploader(
    "Upload Inventory CSV (Optional)",
    type=["csv"],
    help="Columns needed: date, product, sales, unit_price, current_stock",
)

@st.cache_data
def load_and_forecast(csv_bytes: bytes | None = None, csv_path: str = "inventory_data.csv"):
    if csv_bytes is not None:
        df = pd.read_csv(io.BytesIO(csv_bytes))
        source_label = "Uploaded CSV"
    else:
        df = pd.read_csv(csv_path)
        source_label = csv_path

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["product", "date"])

    df["day_of_week"] = df["date"].dt.day_of_week
    df["lag_1"] = df.groupby("product")["sales"].shift(1)
    df["rolling_7"] = df.groupby("product")["sales"].transform(
        lambda x: x.shift(1).rolling(7).mean()
    )
    df = df.dropna()

    if df.empty:
        raise ValueError("Not enough rows after lag/rolling window (need ~8+ days per product).")

    cutoff_date = df["date"].max() - pd.Timedelta(days=7)
    train = df[df["date"] <= cutoff_date]
    test = df[df["date"] > cutoff_date].copy()

    if train.empty or test.empty:
        # Fallback split if custom CSV has a short date range
        split_idx = max(1, int(len(df) * 0.8))
        train = df.iloc[:split_idx]
        test = df.iloc[split_idx:].copy()

    features = ["day_of_week", "lag_1", "rolling_7", "unit_price"]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(train[features], train["sales"])

    preds = model.predict(test[features])
    mae = mean_absolute_error(test["sales"], preds)
    test["predicted_sales"] = np.clip(preds.round(), 0, None)

    summary = test.groupby(
        ["product", "unit_price", "current_stock"], as_index=False
    )["predicted_sales"].sum()
    summary = summary.rename(columns={"predicted_sales": "predicted_7day_demand"})
    summary["reorder_qty"] = (
        summary["predicted_7day_demand"] - summary["current_stock"]
    ).clip(lower=0)
    summary["reorder_cost"] = summary["reorder_qty"] * summary["unit_price"]
    return mae, summary, source_label

try:
    file_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    mae, summary, source_label = load_and_forecast(csv_bytes=file_bytes)
except FileNotFoundError:
    st.error("inventory_data.csv kidaikkala. Modhalla `py create_sample_data.py` run pannu illa CSV upload pannu.")
    st.stop()
except ValueError as err:
    st.error(f"CSV format issue: {err}")
    st.stop()

st.caption(f"Data source: **{source_label}**")

max_budget = int(summary["reorder_cost"].sum())
budget = st.sidebar.slider(
    "Reorder Budget (₹)",
    min_value=0,
    max_value=max(max_budget, 1000),
    value=min(35000, max_budget),
    step=500,
)

summary = summary.sort_values("reorder_cost", ascending=False).copy()
summary["priority_score"] = np.where(
    summary["reorder_cost"] > 0,
    summary["predicted_7day_demand"] / summary["unit_price"],
    0,
)
prioritized = summary.sort_values(
    ["reorder_qty", "priority_score"], ascending=[False, False]
).copy()

remaining = budget
approved_qty = []
for _, row in prioritized.iterrows():
    cost_per_unit = row["unit_price"]
    needed_qty = int(row["reorder_qty"])
    if needed_qty <= 0 or cost_per_unit <= 0 or remaining < cost_per_unit:
        approved_qty.append(0)
    else:
        can_buy = min(needed_qty, int(remaining // cost_per_unit))
        approved_qty.append(can_buy)
        remaining -= can_buy * cost_per_unit

prioritized["approved_qty"] = approved_qty
prioritized["approved_cost"] = prioritized["approved_qty"] * prioritized["unit_price"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model MAE", f"{mae:.2f} units")
c2.metric("Full Reorder Cost", f"₹{max_budget:,.0f}")
c3.metric("Approved Spend", f"₹{prioritized['approved_cost'].sum():,.0f}")
c4.metric("Remaining Budget", f"₹{budget - prioritized['approved_cost'].sum():,.0f}")

st.subheader("Reorder & Budget Allocation")
st.dataframe(
    prioritized[
        [
            "product",
            "unit_price",
            "current_stock",
            "predicted_7day_demand",
            "reorder_qty",
            "approved_qty",
            "approved_cost",
        ]
    ],
    use_container_width=True,
)

fig = px.bar(
    prioritized,
    x="product",
    y=["reorder_qty", "approved_qty"],
    barmode="group",
    title="Recommended vs Budget-Approved Reorder Quantity",
)
st.plotly_chart(fig, use_container_width=True)

st.download_button(
    "Download Order Plan (CSV)",
    data=prioritized.to_csv(index=False).encode("utf-8"),
    file_name="stocksense_order_plan.csv",
    mime="text/csv",
)