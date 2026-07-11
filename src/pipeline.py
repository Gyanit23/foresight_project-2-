"""
Project FORESIGHT - Data Pipeline (D1)
Ingests the four raw extracts, cleans and unifies them, engineers features,
and writes ONE analysis-ready weekly SKU-level dataset.

Run: python src/pipeline.py
Re-runs end-to-end from raw CSVs with this single command.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

log = {"steps": []}


def note(msg):
    print("  -", msg)
    log["steps"].append(msg)


# ---------------------------------------------------------------- ingest ---
def ingest():
    print("[1/5] Ingesting raw extracts...")
    sales = pd.read_csv(RAW / "sales_daily.csv", parse_dates=["date"])
    sku = pd.read_csv(RAW / "sku_master.csv", parse_dates=["launch_date"])
    cal = pd.read_csv(RAW / "calendar.csv", parse_dates=["date"])
    cal["promo_event"] = cal["promo_event"].fillna("")
    inv = pd.read_csv(RAW / "inventory_snapshots.csv", parse_dates=["date"])
    note(f"sales_daily: {len(sales):,} rows | sku_master: {len(sku):,} rows | "
         f"calendar: {len(cal):,} rows | inventory_snapshots: {len(inv):,} rows")
    return sales, sku, cal, inv


# ---------------------------------------------------------------- clean ----
def clean_sku_master(sku):
    print("[2/5] Cleaning sku_master...")
    before = len(sku)
    sku["category"] = sku["category"].str.strip().str.title()
    dupes = sku.duplicated(subset="sku_id").sum()
    sku = sku.drop_duplicates(subset="sku_id", keep="first")
    n_missing_subcat = sku["subcategory"].isna().sum()
    sku["subcategory"] = sku["subcategory"].fillna(sku["category"] + " - General")
    note(f"Standardised {sku['category'].nunique()} category labels (mixed case -> Title Case)")
    note(f"Dropped {dupes} duplicate SKU rows (kept first occurrence) — {before}->{len(sku)}")
    note(f"Filled {n_missing_subcat} missing subcategory values with a category-level fallback")
    return sku


def clean_sales(sales):
    print("[3/5] Cleaning sales_daily...")
    before = len(sales)
    dupes = sales.duplicated(subset=["date", "sku_id"]).sum()
    sales = sales.drop_duplicates(subset=["date", "sku_id"], keep="first")

    neg = (sales["units_sold"] < 0).sum()
    sales.loc[sales["units_sold"] < 0, "units_sold"] = 0  # treat as data noise, floor at 0

    n_missing_rev = sales["revenue"].isna().sum()
    sales["revenue"] = sales["revenue"].fillna(sales["units_sold"] * sales["unit_price"])

    note(f"Dropped {dupes} duplicate sku-date rows — {before}->{len(sales)}")
    note(f"Floored {neg} negative units_sold values to 0 (return/adjustment noise)")
    note(f"Imputed {n_missing_rev} missing revenue values as units_sold * unit_price")
    return sales


def clean_inventory(inv):
    print("[4/5] Cleaning inventory_snapshots...")
    n_missing_lt = inv["lead_time_days"].isna().sum()
    median_lt = inv.groupby("sku_id")["lead_time_days"].transform("median")
    inv["lead_time_days"] = inv["lead_time_days"].fillna(median_lt)
    inv["lead_time_days"] = inv["lead_time_days"].fillna(inv["lead_time_days"].median())
    note(f"Imputed {n_missing_lt} missing lead_time_days with per-SKU median (fallback: global median)")
    return inv


# ------------------------------------------------------------ aggregate ----
def to_weekly(sales, cal):
    """Collapse daily sales to weekly SKU-level grain — the forecast grain per the brief."""
    cal_small = cal[["date", "week", "month", "season", "is_holiday", "promo_event"]].copy()
    cal_small["iso_year"] = cal_small["date"].dt.isocalendar().year
    cal_small["week_start"] = cal_small["date"] - pd.to_timedelta(cal_small["date"].dt.weekday, unit="D")

    sales = sales.merge(cal_small[["date", "week_start", "iso_year", "week"]], on="date", how="left")
    weekly = (
        sales.groupby(["sku_id", "week_start"])
        .agg(units_sold=("units_sold", "sum"),
             revenue=("revenue", "sum"),
             avg_price=("unit_price", "mean"),
             promo_days=("promo_flag", "sum"))
        .reset_index()
    )
    weekly["promo_flag"] = (weekly["promo_days"] > 0).astype(int)
    return weekly


def add_calendar_features(weekly, cal):
    cal_small = cal[["date", "week", "month", "season", "is_holiday", "promo_event"]].copy()
    cal_small["week_start"] = cal_small["date"] - pd.to_timedelta(cal_small["date"].dt.weekday, unit="D")
    wk_cal = (
        cal_small.groupby("week_start")
        .agg(week=("week", "first"), month=("month", "first"),
             season=("season", "first"),
             is_holiday_week=("is_holiday", "max"),
             promo_event=("promo_event", lambda s: s[s != ""].mode().iloc[0] if (s != "").any() else ""))
        .reset_index()
    )
    return weekly.merge(wk_cal, on="week_start", how="left")


def add_sku_features(weekly, sku):
    return weekly.merge(sku[["sku_id", "category", "subcategory", "launch_date", "unit_cost", "list_price"]],
                         on="sku_id", how="left")


def add_time_series_features(weekly):
    """Lag / rolling features per SKU — computed strictly on past values only (no leakage)."""
    weekly = weekly.sort_values(["sku_id", "week_start"]).reset_index(drop=True)
    g = weekly.groupby("sku_id")["units_sold"]
    for lag in [1, 2, 4, 8]:
        weekly[f"lag_{lag}"] = g.shift(lag)
    weekly["roll_mean_4"] = g.shift(1).rolling(4).mean().reset_index(level=0, drop=True)
    weekly["roll_mean_8"] = g.shift(1).rolling(8).mean().reset_index(level=0, drop=True)
    weekly["roll_std_4"] = g.shift(1).rolling(4).std().reset_index(level=0, drop=True)
    weekly["weeks_since_launch"] = ((weekly["week_start"] - weekly["launch_date"]).dt.days // 7).clip(lower=0)
    return weekly


def add_inventory_position(weekly, inv):
    inv2 = inv.rename(columns={"date": "week_start"})
    return weekly.merge(inv2, on=["sku_id", "week_start"], how="left")


def latest_dq_report(sales, sku, inv, log):
    report = {
        "generated_rows": {
            "sales_daily": int(len(sales)),
            "sku_master": int(len(sku)),
            "inventory_snapshots": int(len(inv)),
        },
        "cleaning_log": log["steps"],
    }
    with open(PROC / "data_quality_log.json", "w") as f:
        json.dump(report, f, indent=2, default=str)


def main():
    sales, sku, cal, inv = ingest()

    sku = clean_sku_master(sku)
    sales = clean_sales(sales)
    inv = clean_inventory(inv)

    print("[5/5] Aggregating to weekly grain and engineering features...")
    weekly = to_weekly(sales, cal)
    weekly = add_calendar_features(weekly, cal)
    weekly = add_sku_features(weekly, sku)
    weekly = add_time_series_features(weekly)
    weekly = add_inventory_position(weekly, inv)

    # drop rows before a SKU's launch (shouldn't exist, but guard)
    weekly = weekly[weekly["week_start"] >= weekly["launch_date"]].reset_index(drop=True)

    out_path = PROC / "weekly_analysis_ready.csv"
    weekly.to_csv(out_path, index=False)
    note(f"Wrote analysis-ready dataset: {out_path.name} ({len(weekly):,} rows, {weekly['sku_id'].nunique()} SKUs)")

    latest_dq_report(sales, sku, inv, log)
    print(f"\nDone. Analysis-ready dataset -> {out_path}")
    print(f"Data-quality log -> {PROC / 'data_quality_log.json'}")


if __name__ == "__main__":
    main()
