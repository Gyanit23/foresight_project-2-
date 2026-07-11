"""
Project FORESIGHT - Demand Forecast Model (D3)
Baseline: seasonal-naive (same week, prior cycle -> here: 4-week-back or 52-week-back fallback).
Model: LightGBM gradient-boosted trees on lag / rolling / calendar features.
Validation: rolling-origin backtest (never a random split for time series).
Metric: WAPE (primary), MAPE + bias (secondary).
No leakage: all features at week t use only data known before week t.

Run: python src/forecast.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb # type: ignore

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

HORIZON = 6          # weeks ahead to forecast (per brief: 6-8 weeks)
N_BACKTEST_FOLDS = 4  # rolling-origin folds
FEATURES = [
    "lag_1", "lag_2", "lag_4", "lag_8",
    "roll_mean_4", "roll_mean_8", "roll_std_4",
    "promo_flag", "is_holiday_week", "weeks_since_launch",
    "month", "avg_price",
]
CAT_FEATURES = ["category"]


def wape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    if denom == 0:
        return np.nan
    return np.abs(y_true - y_pred).sum() / denom


def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))


def bias(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(y_pred - y_true))


def seasonal_naive_predict(df, target_col="units_sold", season_lag=4):
    """Predicts week t demand as the value `season_lag` weeks prior for that SKU.
    (4-week lag is used instead of 52-week because our history is shallow per-SKU at
    the start of the series; this mirrors what a real short-history retailer would use.)"""
    df = df.sort_values(["sku_id", "week_start"])
    return df.groupby("sku_id")[target_col].shift(season_lag)


def build_dataset():
    df = pd.read_csv(PROC / "weekly_analysis_ready.csv", parse_dates=["week_start", "launch_date"])
    df = df.sort_values(["sku_id", "week_start"]).reset_index(drop=True)
    df["category"] = df["category"].astype("category")
    df["baseline_pred"] = seasonal_naive_predict(df)
    return df


def rolling_origin_backtest(df):
    """Rolling-origin CV: repeatedly train on the past, test on the next HORIZON weeks."""
    weeks = sorted(df["week_start"].unique())
    n = len(weeks)
    fold_size = HORIZON
    results = []
    model_last = None

    # place folds walking backward from the end so each fold has a clean train/test split
    for fold in range(N_BACKTEST_FOLDS, 0, -1):
        test_end_idx = n - (fold - 1) * fold_size
        test_start_idx = test_end_idx - fold_size
        if test_start_idx <= 30:  # need enough history to build lag features
            continue
        train_cutoff = weeks[test_start_idx - 1]
        test_weeks = weeks[test_start_idx:test_end_idx]

        train = df[df["week_start"] <= train_cutoff].dropna(subset=FEATURES + ["units_sold"])
        test = df[df["week_start"].isin(test_weeks)].copy()
        test_eval = test.dropna(subset=["baseline_pred"])  # need baseline defined to compare fairly
        if len(train) < 200 or len(test_eval) < 50:
            continue

        model = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=-1,
        )
        model.fit(train[FEATURES + CAT_FEATURES], train["units_sold"], categorical_feature=CAT_FEATURES)
        model_last = model

        test_eval = test_eval.dropna(subset=FEATURES)
        preds = model.predict(test_eval[FEATURES + CAT_FEATURES])
        preds = np.clip(preds, 0, None)

        fold_wape_model = wape(test_eval["units_sold"], preds)
        fold_wape_base = wape(test_eval["units_sold"], test_eval["baseline_pred"])
        fold_mape_model = mape(test_eval["units_sold"], preds)
        fold_bias_model = bias(test_eval["units_sold"], preds)

        results.append({
            "fold": fold,
            "train_cutoff": str(train_cutoff.date()),
            "test_weeks": [str(w.date()) for w in test_weeks],
            "n_test_rows": int(len(test_eval)),
            "wape_model": round(float(fold_wape_model), 4),
            "wape_baseline": round(float(fold_wape_base), 4),
            "mape_model": round(float(fold_mape_model), 4),
            "bias_model": round(float(fold_bias_model), 4),
            "model_beats_baseline": bool(fold_wape_model < fold_wape_base),
        })

    return results, model_last


def forecast_future(df, model):
    """Produce a point forecast + naive interval for the next HORIZON weeks per SKU,
    using an iterative (recursive) approach so later weeks use predicted, not actual, lags."""
    last_week = df["week_start"].max()
    future_weeks = [last_week + pd.Timedelta(weeks=i) for i in range(1, HORIZON + 1)]

    hist = df.copy()
    forecasts = []

    # per-SKU residual std from backtest-like in-sample error, used for an 80% interval
    resid_std = (df["units_sold"] - df["baseline_pred"]).groupby(df["sku_id"]).std().fillna(
        (df["units_sold"] - df["baseline_pred"]).std())

    for wk in future_weeks:
        latest = hist.sort_values(["sku_id", "week_start"]).groupby("sku_id").tail(8)
        snap = (
            latest.sort_values(["sku_id", "week_start"])
            .groupby("sku_id")
            .apply(lambda g: pd.Series({
                "lag_1": g["units_sold"].iloc[-1] if len(g) >= 1 else np.nan,
                "lag_2": g["units_sold"].iloc[-2] if len(g) >= 2 else np.nan,
                "lag_4": g["units_sold"].iloc[-4] if len(g) >= 4 else np.nan,
                "lag_8": g["units_sold"].iloc[-8] if len(g) >= 8 else np.nan,
                "roll_mean_4": g["units_sold"].iloc[-4:].mean(),
                "roll_mean_8": g["units_sold"].iloc[-8:].mean(),
                "roll_std_4": g["units_sold"].iloc[-4:].std(),
                "category": g["category"].iloc[-1],
                "avg_price": g["avg_price"].iloc[-1],
                "weeks_since_launch": g["weeks_since_launch"].iloc[-1] + 1,
            }), include_groups=False)
            .reset_index()
        )
        snap["week_start"] = wk
        snap["month"] = wk.month
        snap["promo_flag"] = 0
        snap["is_holiday_week"] = 0
        snap["category"] = snap["category"].astype(df["category"].dtype)

        snap = snap.dropna(subset=FEATURES)
        preds = model.predict(snap[FEATURES + CAT_FEATURES])
        preds = np.clip(preds, 0, None)
        snap["forecast"] = preds
        snap["units_sold"] = snap["forecast"]  # feed forward for next iteration's lags
        snap["baseline_pred"] = snap["lag_4"]

        std = snap["sku_id"].map(resid_std).fillna(resid_std.median())
        snap["forecast_lo80"] = np.clip(snap["forecast"] - 1.28 * std, 0, None)
        snap["forecast_hi80"] = snap["forecast"] + 1.28 * std

        forecasts.append(snap[["sku_id", "week_start", "forecast", "forecast_lo80", "forecast_hi80"]])
        hist = pd.concat([hist, snap], ignore_index=True, sort=False)

    return pd.concat(forecasts, ignore_index=True)


def main():
    print("Building modelling dataset...")
    df = build_dataset()

    print(f"Running rolling-origin backtest ({N_BACKTEST_FOLDS} folds, {HORIZON}-week horizon)...")
    results, model = rolling_origin_backtest(df)
    for r in results:
        verdict = "MODEL WINS" if r["model_beats_baseline"] else "baseline wins"
        print(f"  Fold {r['fold']}: WAPE model={r['wape_model']:.3f}  baseline={r['wape_baseline']:.3f}  -> {verdict}")

    avg_wape_model = np.mean([r["wape_model"] for r in results])
    avg_wape_base = np.mean([r["wape_baseline"] for r in results])
    improvement = (avg_wape_base - avg_wape_model) / avg_wape_base * 100

    summary = {
        "horizon_weeks": HORIZON,
        "n_folds": len(results),
        "avg_wape_model": round(float(avg_wape_model), 4),
        "avg_wape_baseline": round(float(avg_wape_base), 4),
        "improvement_pct_vs_baseline": round(float(improvement), 2),
        "model_selected": "lightgbm" if avg_wape_model < avg_wape_base else "seasonal_naive",
        "folds": results,
    }
    with open(REPORTS / "backtest_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAverage WAPE — model: {avg_wape_model:.3f} | baseline: {avg_wape_base:.3f} "
          f"| improvement: {improvement:.1f}%")
    print(f"Model selected for production: {summary['model_selected']}")

    print("\nGenerating forward forecast for next", HORIZON, "weeks per SKU...")
    # retrain on ALL available history for the production forecast
    full_train = df.dropna(subset=FEATURES + ["units_sold"])
    final_model = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=-1,
    )
    final_model.fit(full_train[FEATURES + CAT_FEATURES], full_train["units_sold"], categorical_feature=CAT_FEATURES)

    future = forecast_future(df, final_model)
    future.to_csv(PROC / "forecast_future.csv", index=False)

    final_model.booster_.save_model(str(PROC / "lgbm_model.txt"))
    df[["sku_id"]].drop_duplicates().to_csv(PROC / "sku_list.csv", index=False)

    print(f"Forward forecast written -> {PROC / 'forecast_future.csv'} ({len(future):,} rows)")
    print(f"Model saved -> {PROC / 'lgbm_model.txt'}")
    print(f"Backtest summary -> {REPORTS / 'backtest_results.json'}")


if __name__ == "__main__":
    main()
