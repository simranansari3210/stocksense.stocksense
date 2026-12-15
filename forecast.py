import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# NOTE: This runs on SYNTHETIC demo data, not real business data.

DB_PATH = Path("data/inventory.db")
TEST_DAYS = 60   # last 60 days kept aside for testing
HORIZON = 7      # we forecast the next 7 days

FEATURES = [
    "dow", "is_weekend", "month", "day_of_month",
    "festival", "trend", "lag_7", "lag_14", "avg_28",
]


def build_features(qty_series, event_dates):
    """Make model inputs. Every lag uses only OLD data (no leakage)."""
    df = pd.DataFrame({"qty": qty_series})
    df["dow"] = df.index.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["month"] = df.index.month
    df["day_of_month"] = df.index.day
    df["trend"] = np.arange(len(df))

    df["festival"] = 0
    for ev in event_dates:
        gap = np.asarray((ev - df.index).days)
        df.loc[(gap >= 0) & (gap <= 3), "festival"] = 1

    df["lag_7"] = df["qty"].shift(7)    # same day last week
    df["lag_14"] = df["qty"].shift(14)  # same day two weeks ago
    df["avg_28"] = df["qty"].shift(7).rolling(28).mean()
    return df


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    nonzero = actual > 0
    mape = np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100
    return mae, rmse, mape


def new_forest():
    return RandomForestRegressor(
        n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1
    )


conn = sqlite3.connect(DB_PATH)
sales = pd.read_sql(
    "SELECT product_id, date, quantity FROM sales", conn, parse_dates=["date"]
)
products = pd.read_sql("SELECT product_id, name FROM products", conn)
events = pd.read_sql("SELECT date FROM calendar_events", conn, parse_dates=["date"])
event_dates = list(events["date"])

metric_rows, test_frames, future_frames = [], [], []

for pid, name in products.itertuples(index=False):
    s = sales.loc[sales["product_id"] == pid].set_index("date")["quantity"].sort_index()
    hist_range = pd.date_range(s.index.min(), s.index.max())
    s = s.reindex(hist_range, fill_value=0)

    # extend by 7 empty days = the days we want to predict
    ext_range = pd.date_range(
        hist_range[0], hist_range[-1] + pd.Timedelta(days=HORIZON)
    )
    df = build_features(s.reindex(ext_range), event_dates)

    future = df[df["qty"].isna()]
    hist = df[df["qty"].notna()].dropna(subset=FEATURES)

    # time-based split: train on old days, test on the newest days
    train = hist.iloc[:-TEST_DAYS]
    test = hist.iloc[-TEST_DAYS:]

    rf = new_forest()
    rf.fit(train[FEATURES], train["qty"])
    p_rf = rf.predict(test[FEATURES])

    predictions = {
        "Random Forest": p_rf,
        "Last week same day": test["lag_7"].values,
        "Moving average 28d": test["avg_28"].values,
    }
    for model_name, p in predictions.items():
        mae, rmse, mape = metrics(test["qty"], p)
        metric_rows.append((pid, name, model_name, mae, rmse, mape))

    test_frames.append(pd.DataFrame({
        "product_id": pid,
        "date": test.index.strftime("%Y-%m-%d"),
        "actual": test["qty"].values,
        "predicted": p_rf.round(1),
    }))

    # final model learns from ALL history, then predicts next 7 days
    final = new_forest()
    final.fit(hist[FEATURES], hist["qty"])
    p_future = np.clip(final.predict(future[FEATURES]), 0, None)
    future_frames.append(pd.DataFrame({
        "product_id": pid,
        "date": future.index.strftime("%Y-%m-%d"),
        "predicted_qty": p_future.round(1),
        "model": "Random Forest",
    }))

metrics_df = pd.DataFrame(
    metric_rows,
    columns=["product_id", "product", "model", "mae", "rmse", "mape"],
)
metrics_df.to_sql("model_metrics", conn, if_exists="replace", index=False)
pd.concat(test_frames).to_sql("test_predictions", conn, if_exists="replace", index=False)
pd.concat(future_frames).to_sql("forecasts", conn, if_exists="replace", index=False)
conn.commit()

summary = metrics_df.groupby("model")[["mae", "rmse", "mape"]].mean().round(2)
print("\n=== Average accuracy on last", TEST_DAYS, "days (unseen data) ===")
print(summary.to_string())

print("\n=== Random Forest, per product (MAPE %) ===")
rf_rows = metrics_df[metrics_df["model"] == "Random Forest"]
print(rf_rows[["product", "mae", "mape"]].round(2).to_string(index=False))

print("\nSaved tables: model_metrics, test_predictions, forecasts")
print("Reminder: results are on SYNTHETIC data.")
conn.close()