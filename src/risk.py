"""
Project FORESIGHT - Risk Scoring & Decisioning (D4)
Combines the forward forecast with the latest inventory position to score
stockout risk and overstock risk per SKU, and attach a recommended action
and rupee value at stake. Logic is transparent (rule-based), matching the brief.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"


def load():
    weekly = pd.read_csv(PROC / "weekly_analysis_ready.csv", parse_dates=["week_start"])
    forecast = pd.read_csv(PROC / "forecast_future.csv", parse_dates=["week_start"])
    sku_master_cols = weekly[["sku_id", "category", "unit_cost", "list_price"]].drop_duplicates("sku_id")
    return weekly, forecast, sku_master_cols


def latest_inventory_position(weekly):
    """Most recent known on_hand / on_order / lead_time / reorder_point per SKU."""
    inv_cols = ["sku_id", "week_start", "on_hand_units", "on_order_units", "lead_time_days", "reorder_point"]
    inv = weekly[inv_cols].dropna(subset=["on_hand_units"]).sort_values("week_start")
    return inv.groupby("sku_id").tail(1).drop(columns="week_start")


def score_risk(forecast, inv_pos, sku_master):
    horizon_weeks = forecast["week_start"].nunique()
    demand_over_horizon = forecast.groupby("sku_id")["forecast"].sum().rename("forecast_demand_horizon")

    df = inv_pos.merge(demand_over_horizon, on="sku_id", how="left").merge(sku_master, on="sku_id", how="left")
    df["forecast_demand_horizon"] = df["forecast_demand_horizon"].fillna(0)

    # --- stockout risk: forecast demand over lead time vs available stock ---
    weekly_rate = df["forecast_demand_horizon"] / horizon_weeks
    df["demand_over_lead_time"] = weekly_rate * (df["lead_time_days"] / 7.0)
    df["available_stock"] = df["on_hand_units"] + df["on_order_units"]
    df["stockout_gap"] = df["demand_over_lead_time"] - df["available_stock"]
    # normalised 0-1 risk score
    denom = df["demand_over_lead_time"].replace(0, np.nan)
    df["stockout_risk"] = (df["stockout_gap"] / denom).clip(lower=0, upper=1).fillna(0)

    # --- overstock risk: on-hand vs forecast demand over the full horizon ---
    denom2 = df["forecast_demand_horizon"].replace(0, np.nan)
    df["overstock_ratio"] = df["on_hand_units"] / denom2
    # risk scales up once holding > 1.5x the horizon's expected demand, saturating at 4x+
    df["overstock_risk"] = ((df["overstock_ratio"] - 1.5) / (4 - 1.5)).clip(lower=0, upper=1).fillna(0)
    # SKUs with on-hand stock and ~zero forecast demand are maximal overstock risk (dead stock)
    dead_stock = (df["on_hand_units"] > 0) & (df["forecast_demand_horizon"] < 0.5)
    df.loc[dead_stock, "overstock_risk"] = 1.0

    # --- quadrant + recommended action ---
    def quadrant(row):
        so, ov = row["stockout_risk"] >= 0.5, row["overstock_risk"] >= 0.5
        if so and ov:
            return "Watch / Volatile", "Investigate — demand is erratic; review manually."
        if so:
            return "Reorder Now", "Raise a replenishment order before stock runs out."
        if ov:
            return "Markdown / Clear", "Promote or discount to free up capital."
        return "Healthy", "No action needed; leave as is."

    quad = df.apply(quadrant, axis=1, result_type="expand")
    df["risk_quadrant"] = quad[0]
    df["recommended_action"] = quad[1]

    # --- rupee value at stake ---
    df["sales_at_risk_inr"] = np.where(
        df["risk_quadrant"].isin(["Reorder Now", "Watch / Volatile"]),
        np.clip(df["stockout_gap"], 0, None) * df["list_price"],
        0,
    )
    df["capital_locked_inr"] = np.where(
        df["risk_quadrant"].isin(["Markdown / Clear", "Watch / Volatile"]),
        np.clip(df["on_hand_units"] - df["forecast_demand_horizon"], 0, None) * df["unit_cost"],
        0,
    )
    df["value_at_stake_inr"] = df["sales_at_risk_inr"] + df["capital_locked_inr"]

    return df.sort_values("value_at_stake_inr", ascending=False)


def main():
    weekly, forecast, sku_master = load()
    inv_pos = latest_inventory_position(weekly)
    scored = score_risk(forecast, inv_pos, sku_master)

    out_cols = ["sku_id", "category", "on_hand_units", "on_order_units", "lead_time_days",
                "reorder_point", "forecast_demand_horizon", "stockout_risk", "overstock_risk",
                "risk_quadrant", "recommended_action", "sales_at_risk_inr", "capital_locked_inr",
                "value_at_stake_inr"]
    scored[out_cols].to_csv(PROC / "risk_scored.csv", index=False)

    summary = {
        "n_skus": int(len(scored)),
        "by_quadrant": scored["risk_quadrant"].value_counts().to_dict(),
        "total_sales_at_risk_inr": round(float(scored["sales_at_risk_inr"].sum()), 2),
        "total_capital_locked_inr": round(float(scored["capital_locked_inr"].sum()), 2),
        "total_value_at_stake_inr": round(float(scored["value_at_stake_inr"].sum()), 2),
    }
    with open(REPORTS / "risk_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("Risk scoring complete.")
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nFull risk table -> {PROC / 'risk_scored.csv'}")


if __name__ == "__main__":
    main()
