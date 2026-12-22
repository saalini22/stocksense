import pandas as pd
import numpy as np

np.random.seed(42)

dates = pd.date_range(end="2026-12-20", periods=90)
products = [
    ("Rice 5kg", 280, 18),
    ("Cooking Oil 1L", 145, 25),
    ("Milk 500ml", 28, 40),
    ("Bread", 45, 12),
    ("Sugar 1kg", 48, 30),
    ("Tea Powder 250g", 110, 10),
    ("Biscuits Pack", 20, 60),
    ("Detergent 1kg", 160, 15),
    ("Toothpaste", 65, 22),
    ("Eggs (12 pack)", 85, 8),
]

rows = []
for product_name, price, current_stock in products:
    base_demand = np.random.randint(5, 20)
    for d in dates:
        # Weekend sales slightly higher
        weekend_boost = 4 if d.dayofweek >= 5 else 0
        sales = max(0, int(base_demand + weekend_boost + np.random.normal(0, 3)))
        rows.append({
            "date": d.strftime("%Y-%m-%d"),
            "product": product_name,
            "unit_price": price,
            "sales": sales,
            "current_stock": current_stock
        })

df = pd.DataFrame(rows)
df.to_csv("inventory_data.csv", index=False)
print("inventory_data.csv created successfully! Total rows:", len(df))