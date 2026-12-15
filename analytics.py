import math
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

# NOTE: Runs on SYNTHETIC demo data. Needs forecast.py to be run first.

DB_PATH = Path("data/inventory.db")
Z = 1.65          # about 95% service level
REVIEW_DAYS = 7   # we place orders once a week

conn = sqlite3.connect(DB_PATH)
today = pd.Timestamp(date.today())

products = pd.read_sql(
    """
    SELECT p.product_id, p.name, p.category, p.price, p.min_stock,
           s.name AS supplier, s.lead_time_days
    FROM products p JOIN suppliers s ON p.supplier_id = s.supplier_id
    """,
    conn,
)
batches = pd.read_sql(
    "SELECT product_id, quantity, expiry_date FROM batches",
    conn, parse_dates=["expiry_date"],
)
forecasts = pd.read_sql(
    "SELECT product_id, date, predicted_qty FROM forecasts",
    conn, parse_dates=["date"],
)
sales = pd.read_sql(
    "SELECT product_id, date, quantity FROM sales",
    conn, parse_dates=["date"],
)
metrics = pd.read_sql(
    "SELECT product_id, rmse FROM model_metrics WHERE model = 'Random Forest'",
    conn,
)

stock = batches.groupby("product_id").agg(
    stock=("quantity", "sum"), expiry=("expiry_date", "min")
).reset_index()

fc = forecasts.groupby("product_id").agg(
    forecast_daily=("predicted_qty", "mean"),
    forecast_7d=("predicted_qty", "sum"),
).reset_index()

last_date = sales["date"].max()
recent = sales[sales["date"] > last_date - pd.Timedelta(days=7)]
last7 = recent.groupby("product_id")["quantity"].sum().rename("last_7d").reset_index()

df = (
    products.merge(stock, on="product_id", how="left")
    .merge(fc, on="product_id", how="left")
    .merge(last7, on="product_id", how="left")
    .merge(metrics, on="product_id", how="left")
)
df["rmse"] = df["rmse"].fillna(df["rmse"].mean())

# ---- 1. Stockout risk ----
df["days_left"] = df["stock"] / df["forecast_daily"].clip(lower=0.1)


def risk_level(r):
    if r["days_left"] < r["lead_time_days"]:
        return "High"
    if r["days_left"] < r["lead_time_days"] + 3 or r["stock"] < r["min_stock"]:
        return "Medium"
    return "Low"


df["risk"] = df.apply(risk_level, axis=1)

# ---- 2. Reorder quantity ----
cover = df["lead_time_days"] + REVIEW_DAYS
df["safety_stock"] = Z * df["rmse"] * cover.pow(0.5)
df["target_stock"] = df["forecast_daily"] * cover + df["safety_stock"]
df["reorder_qty"] = (df["target_stock"] - df["stock"]).apply(
    lambda x: max(0, math.ceil(x))
)


def reorder_reason(r):
    if r["reorder_qty"] == 0:
        return (
            f"No order needed. Stock {r['stock']:.0f} lasts "
            f"{r['days_left']:.1f} days, enough for supplier lead time "
            f"of {r['lead_time_days']} days plus review period."
        )
    return (
        f"Stock {r['stock']:.0f} lasts only {r['days_left']:.1f} days; "
        f"supplier needs {r['lead_time_days']} days. Need "
        f"{r['target_stock']:.0f} units to cover {cover[r.name]:.0f} days "
        f"(forecast {r['forecast_daily']:.1f}/day plus safety stock "
        f"{r['safety_stock']:.0f}), so order {r['reorder_qty']}."
    )


df["reorder_reason"] = df.apply(reorder_reason, axis=1)

# ---- 3. Expiry and waste ----
df["days_to_expiry"] = (df["expiry"] - today).dt.days
expected_sold = df["forecast_daily"] * df["days_to_expiry"].clip(lower=0)
df["waste_units"] = (df["stock"] - expected_sold).clip(lower=0)
df.loc[df["days_to_expiry"] > 30, "waste_units"] = 0
df["waste_value"] = df["waste_units"] * df["price"]


def expiry_status(d):
    if d <= 0:
        return "Expired"
    if d <= 7:
        return "Expiring in 7 days"
    if d <= 30:
        return "Expiring in 30 days"
    return "OK"


def expiry_action(r):
    if r["days_to_expiry"] <= 0:
        return "Remove from shelf"
    if r["waste_units"] > 0:
        return "Discount or promote now; avoid extra ordering"
    return "Sell normally"


df["expiry_status"] = df["days_to_expiry"].apply(expiry_status)
df["expiry_action"] = df.apply(expiry_action, axis=1)

# ---- 4. Demand change ----
df["demand_change_pct"] = (
    (df["forecast_7d"] - df["last_7d"]) / df["last_7d"].clip(lower=1) * 100
)

# ---- 5. Plain-language insights (made only from the numbers above) ----
insights = []
for _, r in df.iterrows():
    if r["risk"] == "High":
        insights.append((
            "High risk",
            f"{r['name']} may run out in about {r['days_left']:.0f} days, "
            f"but the supplier needs {r['lead_time_days']} days. "
            f"Order {r['reorder_qty']} units now.",
        ))
    elif r["reorder_qty"] > 0:
        insights.append((
            "Reorder",
            f"Consider replenishing {r['name']}: order {r['reorder_qty']} units.",
        ))
    if r["demand_change_pct"] > 10:
        insights.append((
            "Demand up",
            f"{r['name']} demand is expected to increase about "
            f"{r['demand_change_pct']:.0f}% next week compared with last week.",
        ))
    elif r["demand_change_pct"] < -10:
        insights.append((
            "Demand down",
            f"{r['name']} is expected to sell about "
            f"{abs(r['demand_change_pct']):.0f}% less next week than last week.",
        ))
    if r["waste_units"] > 0:
        insights.append((
            "Expiry",
            f"{r['name']}: about {r['waste_units']:.0f} units may stay unsold "
            f"before expiry (worth Rs {r['waste_value']:.0f}). "
            f"Consider a discount.",
        ))

insights_df = pd.DataFrame(insights, columns=["type", "message"])

df["expiry"] = df["expiry"].dt.strftime("%Y-%m-%d")
df.to_sql("product_analysis", conn, if_exists="replace", index=False)
insights_df.to_sql("insights", conn, if_exists="replace", index=False)
conn.commit()

# ---- Print results ----
print("\n=== STOCKOUT RISK AND REORDER ===")
cols = ["name", "stock", "forecast_daily", "days_left",
        "lead_time_days", "risk", "reorder_qty"]
print(df[cols].round(1).to_string(index=False))

print("\n=== EXPIRY ALERTS ===")
alerts = df[df["expiry_status"] != "OK"]
if alerts.empty:
    print("No expiry alerts.")
else:
    print(alerts[["name", "stock", "days_to_expiry", "expiry_status",
                  "waste_units", "expiry_action"]].round(1).to_string(index=False))

print("\n=== INSIGHTS ===")
for kind, msg in insights:
    print(f"[{kind}] {msg}")

print("\nSaved tables: product_analysis, insights")
print("Reminder: results are on SYNTHETIC data.")
conn.close()