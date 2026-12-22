# StockSense — Retail Inventory Demand & Budget Optimizer

StockSense is a retail inventory forecasting and budget-prioritized reorder web app built with Python, Scikit-learn, Streamlit, and Plotly. It predicts 7-day product demand from historical sales, recommends reorder quantities, and allocates a user-defined budget using a priority ratio.

## Live Demo
[https://stocksense-9jz9yntdxs2y8gn3qhusvy.streamlit.app/](https://stocksense-9jz9yntdxs2y8gn3qhusvy.streamlit.app/)

## Key Features
- **Flexible Inputs:** Upload CSV/Excel (`.xlsx`) files, enter data manually via an editable table (`st.data_editor`), or load a 1-click sample template.
- **Smart Forecasting & Fallback Guard:** Uses a Random Forest Regressor with lag & rolling features, and automatically falls back to mean-based forecasting for small datasets to prevent crashes.
- **Budget Optimization:** Dynamically allocates a user-defined reorder budget based on demand-to-price priority.
- **Visuals & Export:** Interactive Plotly bar chart and downloadable CSV order plan.

## Tech Stack
- **Python**
- **Pandas & NumPy** (data processing, lag & rolling features)
- **Scikit-learn** (Random Forest Regressor)
- **Streamlit** (interactive dashboard, `st.data_editor`, file uploader)
- **Plotly** (bar chart visualization)
- **openpyxl** (Excel `.xlsx` file upload support)

## Project Structure
- `create_sample_data.py` — Generates sample daily inventory & sales data (`inventory_data.csv`)
- `forecast.py` — Standalone `run_forecast()` module with Random Forest ML and fallback logic
- `app.py` — Streamlit dashboard with CSV/Excel upload, manual entry, budget slider, chart, and CSV export
- `inventory_data.csv` — Sample dataset (10 days × 3 products)
- `requirements.txt` — Python dependencies

## Required Data Columns
Custom CSV/Excel files must include:
- `date`
- `product`
- `sales`
- `unit_price`
- `current_stock`
- 
## How to Run
```powershell
py create_sample_data.py
py forecast.py
py -m streamlit run app.py
py create_sample_data.py
py forecast.py
py -m streamlit run app.py
