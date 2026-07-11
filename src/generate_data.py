"""
Project FORESIGHT - synthetic data generator
Simulates NorthBay Living's raw extracts: sales_daily, sku_master, calendar, inventory_snapshots.
Deliberately imperfect (missing values, duplicates, inconsistent labels) so cleaning is part of the pipeline.
Deterministic (fixed seed) so results are reproducible.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2025-12-28")  # 2 full years of weekly seasonality
DATES = pd.date_range(START, END, freq="D")

CATEGORIES = {
    "Furniture": ["Sofas", "Chairs", "Tables"],
    "Decor": ["Wall Art", "Rugs", "Candles"],
    "Small Appliances": ["Kettles", "Blenders", "Heaters"],
    "Bedding": ["Sheets", "Pillows", "Comforters"],
}

N_SKUS = 200


def make_sku_master():
    rows = []
    cats = list(CATEGORIES.keys())
    for i in range(1, N_SKUS + 1):
        sku_id = f"SKU{i:04d}"
        cat = RNG.choice(cats, p=[0.30, 0.30, 0.20, 0.20])
        subcat = RNG.choice(CATEGORIES[cat])
        launch_offset = RNG.integers(0, (END - START).days - 30)
        launch_date = START + pd.Timedelta(days=int(launch_offset))
        unit_cost = round(float(RNG.uniform(8, 220)), 2)
        margin_mult = RNG.uniform(1.6, 2.8)
        list_price = round(unit_cost * margin_mult, 2)
        rows.append([sku_id, cat, subcat, launch_date, unit_cost, list_price])
    df = pd.DataFrame(rows, columns=["sku_id", "category", "subcategory", "launch_date",
                                      "unit_cost", "list_price"])

    # --- inject messiness ---
    # inconsistent category labels
    df.loc[df.sample(frac=0.05, random_state=1).index, "category"] = df["category"].str.upper()
    df.loc[df.sample(frac=0.03, random_state=2).index, "category"] = df["category"].str.lower()
    # a few missing subcategories
    df.loc[df.sample(frac=0.02, random_state=3).index, "subcategory"] = np.nan
    # duplicate a handful of SKU rows (common export bug)
    dupes = df.sample(frac=0.02, random_state=4)
    df = pd.concat([df, dupes], ignore_index=True)
    return df


def make_calendar():
    df = pd.DataFrame({"date": DATES})
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["season"] = df["month"] % 12 // 3 + 1
    df["season"] = df["season"].map({1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"})
    # simple US-style holiday flags
    holidays = pd.to_datetime([
        "2024-01-01", "2024-07-04", "2024-11-28", "2024-12-25",
        "2025-01-01", "2025-07-04", "2025-11-27", "2025-12-25",
    ])
    df["is_holiday"] = df["date"].isin(holidays).astype(int)
    # promo events: two big sales windows a year (spring clearance, BFCM)
    df["promo_event"] = ""
    bfcm_2024 = (df["date"] >= "2024-11-25") & (df["date"] <= "2024-12-02")
    bfcm_2025 = (df["date"] >= "2025-11-24") & (df["date"] <= "2025-12-01")
    spring_2024 = (df["date"] >= "2024-03-15") & (df["date"] <= "2024-03-22")
    spring_2025 = (df["date"] >= "2025-03-14") & (df["date"] <= "2025-03-21")
    df.loc[bfcm_2024 | bfcm_2025, "promo_event"] = "BFCM"
    df.loc[spring_2024 | spring_2025, "promo_event"] = "Spring Clearance"
    return df


def make_sales(sku_master, calendar):
    sku_ids = sku_master["sku_id"].unique()
    cal = calendar.set_index("date")
    rows = []
    for sku_id in sku_ids:
        row = sku_master[sku_master.sku_id == sku_id].iloc[0]
        base_demand = RNG.uniform(0.5, 12)  # units/day baseline, varies hugely by SKU (long tail)
        # a chunk of SKUs are near-dead stock
        if RNG.random() < 0.12:
            base_demand *= 0.15
        trend = RNG.uniform(-0.0003, 0.0006)
        weekly_amp = RNG.uniform(0.1, 0.4)
        season_amp = RNG.uniform(0.05, 0.35)
        noise_sigma = RNG.uniform(0.3, 0.9)
        launch = row.launch_date

        for d in DATES:
            if d < launch:
                continue
            t = (d - START).days
            dow = d.dayofweek  # 0=Mon
            weekly_season = 1 + weekly_amp * (1 if dow >= 5 else -0.3)  # weekend lift
            annual_season = 1 + season_amp * np.sin(2 * np.pi * (t % 365) / 365 + RNG.uniform(0, 1))
            promo = cal.loc[d, "promo_event"] if d in cal.index else ""
            promo_flag = 1 if promo != "" else 0
            promo_lift = 2.4 if promo_flag else 1.0
            holiday_lift = 0.6 if (d in cal.index and cal.loc[d, "is_holiday"] == 1) else 1.0

            mean = base_demand * (1 + trend * t) * weekly_season * annual_season * promo_lift * holiday_lift
            mean = max(mean, 0.01)
            units = RNG.poisson(mean * RNG.lognormal(0, noise_sigma * 0.3))
            price = row.list_price * (0.75 if promo_flag else 1.0)
            revenue = round(units * price, 2)
            rows.append([d, sku_id, int(units), revenue, round(price, 2), promo_flag])

    df = pd.DataFrame(rows, columns=["date", "sku_id", "units_sold", "revenue", "unit_price", "promo_flag"])

    # --- inject messiness ---
    # missing values in revenue for a slice of rows (export glitch)
    miss_idx = df.sample(frac=0.01, random_state=5).index
    df.loc[miss_idx, "revenue"] = np.nan
    # a few negative units (return/adjustment rows) - real-world noise
    neg_idx = df.sample(frac=0.002, random_state=6).index
    df.loc[neg_idx, "units_sold"] = -df.loc[neg_idx, "units_sold"].abs()
    # duplicate day rows for a few sku-dates
    dupes = df.sample(frac=0.01, random_state=7)
    df = pd.concat([df, dupes], ignore_index=True)
    return df


def make_inventory(sku_master, sales):
    """Weekly inventory snapshots per SKU from a simulated (s, Q) reorder policy with lead-time delay,
    so both stockout-prone and overstocked SKUs naturally occur — a mix of planner skill/luck,
    exactly like a real warehouse."""
    weeks = pd.date_range(START, END, freq="W-MON")
    rows = []
    daily = sales.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily_by_sku = daily.groupby(["sku_id", "date"])["units_sold"].sum().clip(lower=0)

    for sku_id in sku_master["sku_id"].unique():
        row = sku_master[sku_master.sku_id == sku_id].iloc[0]
        lead_time = int(RNG.integers(5, 30))
        avg_daily = max(daily_by_sku.loc[sku_id].mean() if sku_id in daily_by_sku.index.get_level_values(0) else 1, 0.2)
        reorder_point = round(avg_daily * lead_time * RNG.uniform(1.0, 1.5), 0)
        order_qty = avg_daily * lead_time * RNG.uniform(1.5, 3.0)
        on_hand = round(avg_daily * RNG.uniform(15, 55), 0)
        # planner quality varies by SKU: some over-order (overstock), some under-order (stockout-prone)
        planner_bias = RNG.uniform(0.5, 2.2)
        pending_arrivals = []  # list of (arrival_date, qty)

        for wk in weeks:
            if wk < row.launch_date:
                continue
            arrived_today = [q for (d, q) in pending_arrivals if d <= wk]
            if arrived_today:
                on_hand += sum(arrived_today)
                pending_arrivals = [(d, q) for (d, q) in pending_arrivals if d > wk]

            week_sales = daily_by_sku.loc[sku_id].reindex(
                pd.date_range(wk, wk + pd.Timedelta(days=6)), fill_value=0
            ).sum() if sku_id in daily_by_sku.index.get_level_values(0) else 0
            on_hand = max(on_hand - week_sales, 0)

            on_order = sum(q for (_, q) in pending_arrivals)
            if on_hand + on_order < reorder_point and RNG.random() < 0.55:
                qty = round(order_qty * planner_bias * RNG.uniform(0.85, 1.15), 0)
                arrival = wk + pd.Timedelta(days=int(lead_time))
                pending_arrivals.append((arrival, qty))
                on_order = sum(q for (_, q) in pending_arrivals)

            rows.append([wk, sku_id, int(on_hand), int(on_order), lead_time, int(reorder_point)])

    df = pd.DataFrame(rows, columns=["date", "sku_id", "on_hand_units", "on_order_units",
                                      "lead_time_days", "reorder_point"])
    # inject a few missing lead times
    miss_idx = df.sample(frac=0.015, random_state=8).index
    df.loc[miss_idx, "lead_time_days"] = np.nan
    return df


def main():
    sku_master = make_sku_master()
    calendar = make_calendar()
    sales = make_sales(sku_master, calendar)
    inventory = make_inventory(sku_master, sales)

    sku_master.to_csv(RAW / "sku_master.csv", index=False)
    calendar.to_csv(RAW / "calendar.csv", index=False)
    sales.to_csv(RAW / "sales_daily.csv", index=False)
    inventory.to_csv(RAW / "inventory_snapshots.csv", index=False)

    print("Generated:")
    for f in ["sku_master.csv", "calendar.csv", "sales_daily.csv", "inventory_snapshots.csv"]:
        p = RAW / f
        print(f"  {f}: {p.stat().st_size/1024:.1f} KB")


if __name__ == "__main__":
    main()
