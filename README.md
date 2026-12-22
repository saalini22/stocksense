# StockSense — Retail Inventory Demand & Budget Optimizer

StockSense is a retail inventory forecasting and budget-prioritized reorder web app built with Python, Scikit-learn, Streamlit, and Plotly. It predicts 7-day product demand from historical sales, recommends reorder quantities, and allocates a user-defined budget using a priority ratio.
## Live Demo
https://stocksense-9jz9yntdxs2y8gn3qhusvy.streamlit.app/
## Tech Stack
- **Python**
- **Pandas & NumPy** (data processing, lag & rolling features)
- **Scikit-learn** (Random Forest Regressor)
- **Streamlit** (interactive dashboard & file uploader)
- **Plotly** (bar chart visualization)
- **openpyxl** (Excel file support planning)

## Project Structure
- `create_sample_data.py` — Generates sample daily inventory & sales data (`inventory_data.csv`)
- `forecast.py` — Trains the Random Forest model and prints reorder recommendations
- `app.py` — Streamlit dashboard with budget slider, CSV upload, chart, and CSV export
- `requirements.txt` — Python dependencies

## Required Data Columns
Custom CSV/Excel files must include:
- `date`
- `product`
- `sales`
- `unit_price`
- `current_stock`

## How to Run
```powershell
py create_sample_data.py
py forecast.py
py -m streamlit run app.py
