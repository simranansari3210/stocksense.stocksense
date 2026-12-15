import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# NOTE: ALL DATA HERE IS SYNTHETIC (made up for demo).
# It is NOT real business data.

Path("data").mkdir(exist_ok=True)
DB_PATH = Path("data/inventory.db")
DB_PATH.unlink(missing_ok=True)

rng = np.random.default_rng(42)
today = date.today()

# (id, name, phone, lead_time_days)
suppliers = [
    (1, "Fresh Dairy Co", "9000000001", 1),
    (2, "City Bakery Supply", "9000000002", 1),
    (3, "Mega Grocery Wholesale", "9000000003", 4),
    (4, "Daily Needs Traders", "9000000004", 3),
]

# (id, name, category, price, min_stock, supplier_id,
#  avg_daily_demand_used_to_make_fake_sales, shelf_life_days)
products = [
    (1, "Milk 1L", "Dairy", 56, 40, 1, 40, 5),
    (2, "Bread", "Bakery", 40, 30, 2, 30, 4),
    (3, "Eggs Tray", "Dairy", 90, 20, 1, 25, 14),
    (4, "Basmati Rice 5kg", "Grocery", 520, 10, 3, 8, None),
    (5, "Cooking Oil 1L", "Grocery", 165, 20, 3, 15, None),
    (6, "Sugar 1kg", "Grocery", 48, 25, 3, 20, None),
    (7, "Tea 250g", "Beverages", 120, 15, 4, 12, None),
    (8, "Biscuits", "Snacks", 30, 40, 4, 35, None),
    (9, "Soap", "Personal Care", 40, 25, 4, 22, None),
    (10, "Curd 500g", "Dairy", 35, 30, 1, 28, 6),
    (11, "Instant Noodles", "Snacks", 14, 50, 4, 45, None),
    (12, "Detergent 1kg", "Household", 130, 12, 3, 10, None),
]

# Approximate festival dates (sample data)
events = [
    ("2025-12-25", "Christmas"),
    ("2026-03-04", "Holi"),
    ("2026-03-20", "Eid"),
    ("2026-08-28", "Raksha Bandhan"),
    ("2026-09-14", "Ganesh Chaturthi"),
    ("2026-11-08", "Diwali"),
]

conn = sqlite3.connect(DB_PATH)
conn.executescript("""
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE stores (store_id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE suppliers (
    supplier_id INTEGER PRIMARY KEY, name TEXT NOT NULL,
    phone TEXT, lead_time_days INTEGER NOT NULL);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT,
    price REAL NOT NULL, min_stock INTEGER NOT NULL,
    supplier_id INTEGER REFERENCES suppliers(supplier_id));
CREATE TABLE batches (
    batch_id INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id INTEGER REFERENCES products(product_id),
    store_id INTEGER REFERENCES stores(store_id),
    quantity INTEGER NOT NULL, expiry_date TEXT);
CREATE TABLE sales (
    sale_id INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id INTEGER REFERENCES products(product_id),
    store_id INTEGER REFERENCES stores(store_id),
    date TEXT NOT NULL, quantity INTEGER NOT NULL, unit_price REAL NOT NULL);
CREATE TABLE calendar_events (date TEXT PRIMARY KEY, event_name TEXT);
""")

conn.execute("INSERT INTO meta VALUES ('data_source', 'SYNTHETIC DEMO DATA')")
conn.execute("INSERT INTO stores VALUES (1, 'Main Store')")
conn.executemany("INSERT INTO suppliers VALUES (?,?,?,?)", suppliers)
conn.executemany(
    "INSERT INTO products VALUES (?,?,?,?,?,?)",
    [(p[0], p[1], p[2], p[3], p[4], p[5]) for p in products],
)
conn.executemany("INSERT INTO calendar_events VALUES (?,?)", events)

# ---- Fake sales history: last 365 days (up to yesterday) ----
days = pd.date_range(today - timedelta(days=365), today - timedelta(days=1))
sales_rows = []
for i, d in enumerate(days):
    weekend = 1.3 if d.weekday() >= 5 else 1.0
    festival = 1.0
    for ev_date, _ in events:
        gap = (pd.Timestamp(ev_date) - d).days
        if 0 <= gap <= 3:
            festival = 1.4
    for p in products:
        mean = p[6] * weekend * festival * (1 + 0.0004 * i)
        qty = int(rng.poisson(mean))
        sales_rows.append((p[0], 1, d.strftime("%Y-%m-%d"), qty, p[3]))
conn.executemany(
    "INSERT INTO sales (product_id, store_id, date, quantity, unit_price) "
    "VALUES (?,?,?,?,?)",
    sales_rows,
)

# ---- Current stock (one batch per product) ----
for p in products:
    cover_days = int(rng.integers(2, 25))
    qty = int(p[6] * cover_days)
    if p[7] is not None:
        expiry = today + timedelta(days=int(rng.integers(1, p[7] + 1)))
    else:
        expiry = today + timedelta(days=int(rng.integers(120, 400)))
    conn.execute(
        "INSERT INTO batches (product_id, store_id, quantity, expiry_date) "
        "VALUES (?,?,?,?)",
        (p[0], 1, qty, expiry.strftime("%Y-%m-%d")),
    )

conn.commit()

print("Database created: data/inventory.db")
for table in ["suppliers", "products", "batches", "sales", "calendar_events"]:
    n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    print(f"{table}: {n} rows")
conn.close()
