import io
import pandas as pd
import plotly.express as px
import streamlit as st

from forecast import REQUIRED_COLS, run_forecast

st.set_page_config(page_title="StockSense", page_icon="📦", layout="wide")
st.title("📦 StockSense — Inventory Demand & Budget Optimizer")

EMPTY_MANUAL_DF = pd.DataFrame(
    [
        {
            "date": "2026-12-15",
            "product": "",
            "sales": 0,
            "unit_price": 0.0,
            "current_stock": 0,
        }
    ]
)


def _read_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(raw))
    return pd.read_csv(io.BytesIO(raw))


def _load_sample_template(rows: int = 25) -> pd.DataFrame:
    try:
        sample = pd.read_csv("inventory_data.csv")
        return sample.head(rows).copy()
    except FileNotFoundError:
        dates = pd.date_range("2026-12-01", periods=10, freq="D")
        return pd.DataFrame(
            [
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "product": "Tea Powder 250g",
                    "sales": 12 + (i % 4),
                    "unit_price": 120.0,
                    "current_stock": 30,
                }
                for i, d in enumerate(dates)
            ]
        )


@st.cache_data
def cached_forecast(records_json: str):
    df = pd.read_json(io.StringIO(records_json))
    return run_forecast(df)


input_mode = st.sidebar.radio(
    "Input Method",
    ["Upload CSV / Excel", "Manual Entry"],
    help="Upload a file or enter rows manually. Default sample is NOT auto-loaded.",
)

df_input = pd.DataFrame(columns=REQUIRED_COLS)
source_label = ""

if input_mode == "Upload CSV / Excel":
    uploaded_file = st.sidebar.file_uploader(
        "Upload Inventory CSV or XLSX",
        type=["csv", "xlsx"],
        help="Columns needed: date, product, sales, unit_price, current_stock",
    )
    if uploaded_file is not None:
        df_input = _read_uploaded_file(uploaded_file)
        source_label = f"Uploaded: {uploaded_file.name}"
    else:
        st.info(
            "Upload a **CSV/Excel** file from the sidebar, switch to **Manual Entry**, "
            "or load a sample template below."
        )
        if st.button("Load 1-click sample template"):
            st.session_state["manual_df"] = _load_sample_template()
            st.session_state["last_manual_records"] = st.session_state["manual_df"].to_json(
                orient="records", date_format="iso"
            )
            st.rerun()
        st.stop()
else:
    col_b1, col_b2 = st.sidebar.columns(2)
    if col_b1.button("Load Sample"):
        st.session_state["manual_df"] = _load_sample_template()
    if col_b2.button("Clear"):
        st.session_state["manual_df"] = EMPTY_MANUAL_DF.copy()

    base_df = st.session_state.get("manual_df", EMPTY_MANUAL_DF.copy())
    st.subheader("Manual Inventory Input")
    st.caption("Fill `date`, `product`, `sales`, `unit_price`, and `current_stock`, then click Run Forecast.")

    with st.form("manual_forecast_form"):
        edited_df = st.data_editor(
            base_df,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "date": st.column_config.TextColumn("date (YYYY-MM-DD)"),
                "unit_price": st.column_config.NumberColumn("unit_price", min_value=0.0, step=1.0),
                "sales": st.column_config.NumberColumn("sales", min_value=0, step=1),
                "current_stock": st.column_config.NumberColumn("current_stock", min_value=0, step=1),
            },
        )
        submitted = st.form_submit_button("Run Forecast")

    if not submitted and "last_manual_records" not in st.session_state:
        st.info("Enter your rows above and click **Run Forecast**.")
        st.stop()

    if submitted:
        st.session_state["manual_df"] = edited_df.copy()
        st.session_state["last_manual_records"] = edited_df.to_json(orient="records", date_format="iso")

    df_input = pd.read_json(io.StringIO(st.session_state["last_manual_records"]))
    source_label = "Manual Entry (st.data_editor)"

try:
    records_json = df_input.to_json(orient="records", date_format="iso")
    mae, summary, mode = cached_forecast(records_json)
except ValueError as err:
    st.error(f"Input issue: {err}")
    st.stop()

st.caption(f"Data source: **{source_label}** (`{mode}`)")

max_budget = int(summary["reorder_cost"].sum())
budget = st.sidebar.slider(
    "Reorder Budget (₹)",
    min_value=0,
    max_value=max(max_budget, 1000),
    value=min(35000, max_budget),
    step=500,
)

prioritized = summary.sort_values(
    ["reorder_qty", "priority_score"], ascending=[False, False]
).copy()

remaining = float(budget)
approved_qty = []
for _, row in prioritized.iterrows():
    cost_per_unit = float(row["unit_price"])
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
