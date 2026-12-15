import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# NOTE: This app shows SYNTHETIC demo data, not real business data.

DB_PATH = Path("data/inventory.db")
RISK_ICON = {"High": "🔴 High", "Medium": "🟡 Medium", "Low": "🟢 Low"}
RISK_COLOR = {"High": "#dc2626", "Medium": "#f59e0b", "Low": "#16a34a"}

st.set_page_config(page_title="StockSense", page_icon="📦", layout="wide")


def q(sql, params=()):
    conn = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql(sql, conn, params=params)
    finally:
        conn.close()


def write(statements):
    conn = sqlite3.connect(DB_PATH)
    try:
        cur = conn.cursor()
        last = None
        for sql, params in statements:
            cur.execute(sql, params)
            last = cur.lastrowid
        conn.commit()
        return last
    finally:
        conn.close()


try:
    pa_all = q("SELECT * FROM product_analysis")
    insights = q("SELECT * FROM insights")
    sales = q("SELECT date, product_id, quantity, unit_price FROM sales")
except Exception:
    st.error("Tables not found. Run setup_data.py, forecast.py and analytics.py first.")
    st.stop()

sales["date"] = pd.to_datetime(sales["date"])
live_ids = q("SELECT product_id FROM products")["product_id"].tolist()
pa = pa_all[pa_all["product_id"].isin(live_ids)].copy()

st.sidebar.title("📦 StockSense")
st.sidebar.caption("AI Inventory Demand Forecasting and Stockout Prevention")
page = st.sidebar.radio(
    "Menu",
    ["Dashboard", "Inventory", "Forecast", "Reorder and Risk",
     "Seasonal Analysis", "Expiry and Waste", "AI Insights"],
)
st.sidebar.warning("Demo uses SYNTHETIC data, not real business data.")


# ------------------------------------------------------------------ Dashboard
if page == "Dashboard":
    st.title("Business Dashboard")
    sales["revenue"] = sales["quantity"] * sales["unit_price"]
    last30 = sales[sales["date"] > sales["date"].max() - pd.Timedelta(days=30)]
    inv_value = (pa["stock"] * pa["price"]).sum()

    row1 = [
        ("Total products", f"{len(pa)}"),
        ("Inventory value", f"Rs {inv_value:,.0f}"),
        ("Sales (last 30 days)", f"Rs {last30['revenue'].sum():,.0f}"),
        ("Low-stock products", f"{int((pa['stock'] < pa['min_stock']).sum())}"),
    ]
    row2 = [
        ("Predicted demand (7 days)", f"{pa['forecast_7d'].sum():,.0f} units"),
        ("Stockout risk (High / Medium)",
         f"{int((pa['risk'] == 'High').sum())} / {int((pa['risk'] == 'Medium').sum())}"),
        ("Reorder recommendations", f"{int((pa['reorder_qty'] > 0).sum())}"),
        ("Expiry alerts", f"{int((pa['expiry_status'] != 'OK').sum())}"),
    ]
    for row in (row1, row2):
        cols = st.columns(4)
        for col, (label, value) in zip(cols, row):
            with col:
                with st.container(border=True):
                    st.metric(label, value)

    left, right = st.columns(2)
    daily = sales.groupby("date")["revenue"].sum().reset_index()
    daily = daily[daily["date"] > daily["date"].max() - pd.Timedelta(days=90)]
    with left:
        fig = px.line(daily, x="date", y="revenue", title="Daily sales (last 90 days)")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.bar(
            pa, x="name", y="days_left", color="risk",
            color_discrete_map=RISK_COLOR,
            title="Days of stock left, by risk level",
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Urgent attention")
    urgent = pa[(pa["risk"] != "Low") | (pa["expiry_status"] != "OK")].copy()
    urgent["risk"] = urgent["risk"].map(RISK_ICON)
    st.dataframe(
        urgent[["name", "stock", "days_left", "risk", "reorder_qty", "expiry_status"]].round(1),
        width="stretch", hide_index=True,
    )


# ------------------------------------------------------------------ Inventory
elif page == "Inventory":
    st.title("Inventory Management")
    if "msg" in st.session_state:
        st.success(st.session_state.pop("msg"))

    inv = q("""
        SELECT p.product_id, p.name, p.category, p.price, p.min_stock,
               s.name AS supplier, s.lead_time_days,
               COALESCE(SUM(b.quantity), 0) AS stock, MIN(b.expiry_date) AS expiry
        FROM products p
        LEFT JOIN suppliers s ON p.supplier_id = s.supplier_id
        LEFT JOIN batches b ON b.product_id = p.product_id
        GROUP BY p.product_id
        ORDER BY p.product_id
    """)
    c1, c2 = st.columns([2, 1])
    search = c1.text_input("Search product")
    cats = ["All"] + sorted(inv["category"].dropna().unique().tolist())
    cat = c2.selectbox("Category", cats)

    view = inv.copy()
    if search:
        view = view[view["name"].str.contains(search, case=False, na=False)]
    if cat != "All":
        view = view[view["category"] == cat]
    view["status"] = np.where(view["stock"] < view["min_stock"], "🟡 Low stock", "🟢 OK")
    st.dataframe(view, width="stretch", hide_index=True)

    tab_add, tab_edit, tab_del = st.tabs(["Add product", "Edit product", "Delete product"])

    with tab_add:
        sup = q("SELECT supplier_id, name FROM suppliers")
        with st.form("add_form"):
            name = st.text_input("Product name")
            category = st.text_input("Category")
            price = st.number_input("Price (Rs)", min_value=0.0, value=10.0)
            min_stock = st.number_input("Minimum stock level", min_value=0, value=10)
            supplier = st.selectbox("Supplier", sup["name"].tolist())
            qty = st.number_input("Current stock quantity", min_value=0, value=0)
            expiry = st.date_input("Expiry date")
            ok = st.form_submit_button("Add product")
        if ok:
            if not name.strip():
                st.error("Product name is required.")
            elif name.strip().lower() in inv["name"].str.lower().tolist():
                st.error("A product with this name already exists.")
            else:
                sid = int(sup.loc[sup["name"] == supplier, "supplier_id"].iloc[0])
                new_id = write([(
                    "INSERT INTO products (name, category, price, min_stock, supplier_id) "
                    "VALUES (?,?,?,?,?)",
                    (name.strip(), category.strip(), float(price), int(min_stock), sid),
                )])
                if qty > 0:
                    write([(
                        "INSERT INTO batches (product_id, store_id, quantity, expiry_date) "
                        "VALUES (?,?,?,?)",
                        (int(new_id), 1, int(qty), expiry.strftime("%Y-%m-%d")),
                    )])
                st.session_state["msg"] = (
                    f"Added {name.strip()}. Its forecast appears after it has sales history."
                )
                st.rerun()

    with tab_edit:
        pick = st.selectbox("Product to edit", inv["name"].tolist(), key="edit_pick")
        row = inv[inv["name"] == pick].iloc[0]
        pid = int(row["product_id"])
        with st.form("edit_form"):
            new_price = st.number_input(
                "Price (Rs)", min_value=0.0, value=float(row["price"]), key=f"price_{pid}")
            new_min = st.number_input(
                "Minimum stock level", min_value=0, value=int(row["min_stock"]), key=f"min_{pid}")
            add_qty = st.number_input(
                "Add new stock received (units)", min_value=0, value=0, key=f"qty_{pid}")
            new_exp = st.date_input("Expiry date of new stock", key=f"exp_{pid}")
            save = st.form_submit_button("Save changes")
        if save:
            write([("UPDATE products SET price = ?, min_stock = ? WHERE product_id = ?",
                    (float(new_price), int(new_min), pid))])
            if add_qty > 0:
                write([(
                    "INSERT INTO batches (product_id, store_id, quantity, expiry_date) "
                    "VALUES (?,?,?,?)",
                    (pid, 1, int(add_qty), new_exp.strftime("%Y-%m-%d")),
                )])
            st.session_state["msg"] = f"Updated {pick}."
            st.rerun()

    with tab_del:
        dpick = st.selectbox("Product to delete", inv["name"].tolist(), key="del_pick")
        confirm = st.checkbox("I understand this also deletes its stock and sales history")
        if st.button("Delete product", disabled=not confirm):
            did = int(inv.loc[inv["name"] == dpick, "product_id"].iloc[0])
            write([
                ("DELETE FROM batches WHERE product_id = ?", (did,)),
                ("DELETE FROM sales WHERE product_id = ?", (did,)),
                ("DELETE FROM products WHERE product_id = ?", (did,)),
            ])
            st.session_state["msg"] = f"Deleted {dpick}."
            st.rerun()


# ------------------------------------------------------------------ Forecast
elif page == "Forecast":
    st.title("AI Demand Forecast")
    st.caption("Model: Random Forest. Tested on the last 60 days it never saw during training.")

    choice = st.selectbox("Product", pa["name"].tolist())
    pid = int(pa.loc[pa["name"] == choice, "product_id"].iloc[0])
    tp = q("SELECT date, actual, predicted FROM test_predictions WHERE product_id = ?", (pid,))
    fc = q("SELECT date, predicted_qty FROM forecasts WHERE product_id = ?", (pid,))
    mt = q("SELECT model, mae, rmse, mape FROM model_metrics WHERE product_id = ?", (pid,))

    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True):
            st.metric("Weekly demand (next 7 days)", f"{fc['predicted_qty'].sum():,.0f} units")
    with m2:
        with st.container(border=True):
            st.metric("Daily average", f"{fc['predicted_qty'].mean():,.1f} units")
    with m3:
        with st.container(border=True):
            st.metric("Monthly estimate (daily avg x 30)",
                      f"{fc['predicted_qty'].mean() * 30:,.0f} units")

    fig = go.Figure()
    fig.add_scatter(x=tp["date"], y=tp["actual"], name="Actual sales", mode="lines")
    fig.add_scatter(x=tp["date"], y=tp["predicted"], name="Predicted (test period)", mode="lines")
    fig.add_scatter(x=fc["date"], y=fc["predicted_qty"], name="Forecast (next 7 days)",
                    mode="lines+markers", line=dict(dash="dash"))
    fig.update_layout(title=f"{choice}: actual vs predicted demand", xaxis_title="Date",
                      yaxis_title="Units")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Accuracy for this product")
    st.dataframe(mt.round(2), width="stretch", hide_index=True)

    st.subheader("Average accuracy, all products (lower is better)")
    allm = q("""SELECT model, AVG(mae) AS mae, AVG(rmse) AS rmse, AVG(mape) AS mape
                FROM model_metrics GROUP BY model ORDER BY mae""")
    st.dataframe(allm.round(2), width="stretch", hide_index=True)
    st.caption("MAE and RMSE are in units. MAPE is in percent.")

    st.subheader("High-demand and low-demand products")
    rank = pa.sort_values("forecast_daily", ascending=False)
    fig = px.bar(rank, x="name", y="forecast_daily", title="Forecast units per day")
    st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------ Reorder
elif page == "Reorder and Risk":
    st.title("Stockout Risk and Smart Reorder")
    levels = st.multiselect("Risk level", ["High", "Medium", "Low"],
                            default=["High", "Medium", "Low"])
    t = pa[pa["risk"].isin(levels)].copy()
    t["risk"] = t["risk"].map(RISK_ICON)
    t = t[["name", "risk", "stock", "days_left", "lead_time_days",
           "forecast_daily", "safety_stock", "reorder_qty"]]
    t.columns = ["Product", "Risk", "Stock", "Days left", "Supplier lead time (days)",
                 "Forecast per day", "Safety stock", "Order quantity"]
    st.dataframe(t.round(1), width="stretch", hide_index=True)

    st.subheader("Why does the system recommend this?")
    for _, r in pa[pa["reorder_qty"] > 0].iterrows():
        with st.expander(f"{r['name']}: order {int(r['reorder_qty'])} units"):
            st.write(r["reorder_reason"])
    st.caption("Order quantity = forecast demand over (lead time + 7 days) + safety stock - current stock. "
               "Safety stock = 1.65 x forecast error (RMSE) x square root of cover days.")


# ------------------------------------------------------------------ Seasonal
elif page == "Seasonal Analysis":
    st.title("Seasonal Demand Analysis")
    tot = sales.groupby("date")["quantity"].sum().reset_index().sort_values("date")
    tot["dow"] = tot["date"].dt.day_name()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    by_dow = tot.groupby("dow")["quantity"].mean().reindex(order).reset_index()
    fig = px.bar(by_dow, x="dow", y="quantity", title="Average units sold per day of week")
    st.plotly_chart(fig, width="stretch")

    wk_end = tot[tot["dow"].isin(["Saturday", "Sunday"])]["quantity"].mean()
    wk_day = tot[~tot["dow"].isin(["Saturday", "Sunday"])]["quantity"].mean()
    a, b, c = st.columns(3)
    a.metric("Weekday average", f"{wk_day:,.0f} units")
    b.metric("Weekend average", f"{wk_end:,.0f} units")
    c.metric("Weekend vs weekday", f"{(wk_end / wk_day - 1) * 100:+.0f}%")

    tot["month"] = tot["date"].dt.strftime("%Y-%m")
    monthly = tot.groupby("month")["quantity"].mean().reset_index()
    fig = px.line(monthly, x="month", y="quantity", markers=True,
                  title="Average daily units by month")
    st.plotly_chart(fig, width="stretch")

    events = q("SELECT date, event_name FROM calendar_events")
    tot["festival"] = False
    for ev in pd.to_datetime(events["date"]):
        gap = (ev - tot["date"]).dt.days
        tot.loc[(gap >= 0) & (gap <= 3), "festival"] = True
    st.subheader("Festival effect")
    if tot["festival"].any():
        fest = tot[tot["festival"]]["quantity"].mean()
        norm = tot[~tot["festival"]]["quantity"].mean()
        st.write(f"Average daily units in the 3 days before a festival: **{fest:,.0f}** "
                 f"versus **{norm:,.0f}** on other days ({(fest / norm - 1) * 100:+.0f}%).")
    else:
        st.write("No festival dates fall inside the sales history.")
    st.dataframe(events, width="stretch", hide_index=True)

    st.subheader("Unusual demand days")
    tot["z"] = tot.groupby("dow")["quantity"].transform(
        lambda s: (s - s.rolling(8).mean().shift(1)) / s.rolling(8).std().shift(1)
    )
    unusual = tot[tot["z"].abs() > 2.5][["date", "quantity", "z"]].copy()
    if unusual.empty:
        st.write("No unusual days found.")
    else:
        unusual["date"] = unusual["date"].dt.strftime("%Y-%m-%d")
        unusual.columns = ["Date", "Units sold", "Deviation (z-score)"]
        st.dataframe(unusual.round(1), width="stretch", hide_index=True)
    st.caption("A day is unusual when sales differ a lot from the same weekday in the previous 8 weeks.")


# ------------------------------------------------------------------ Expiry
elif page == "Expiry and Waste":
    st.title("Expiry and Waste Management")
    soon = int((pa["days_to_expiry"] <= 7).sum())
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.metric("Products expiring within 7 days", soon)
    with b:
        with st.container(border=True):
            st.metric("Estimated waste value", f"Rs {pa['waste_value'].sum():,.0f}")

    t = pa.sort_values("days_to_expiry")[
        ["name", "stock", "days_to_expiry", "expiry_status",
         "waste_units", "waste_value", "expiry_action"]
    ].round(0)
    t.columns = ["Product", "Stock", "Days to expiry", "Status",
                 "Likely unsold units", "Waste value (Rs)", "Suggested action"]
    st.dataframe(t, width="stretch", hide_index=True)

    waste = pa[pa["waste_value"] > 0]
    if not waste.empty:
        fig = px.bar(waste, x="name", y="waste_value", title="Estimated waste value by product (Rs)")
        st.plotly_chart(fig, width="stretch")
    st.caption("Likely unsold units = stock minus what forecast demand can sell before expiry.")


# ------------------------------------------------------------------ Insights
elif page == "AI Insights":
    st.title("AI Business Insights")
    st.caption("Every sentence is generated from the calculated numbers, not written by hand.")
    icons = {"High risk": "🔴", "Reorder": "🛒", "Demand up": "📈",
             "Demand down": "📉", "Expiry": "⏳"}
    if insights.empty:
        st.write("No insights yet. Run analytics.py.")
    for _, r in insights.iterrows():
        with st.container(border=True):
            st.markdown(f"{icons.get(r['type'], 'ℹ️')} **{r['type']}**  \n{r['message']}")