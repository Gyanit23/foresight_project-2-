"""
Project FORESIGHT - Planning Dashboard (D5)
Run: streamlit run app/dashboard.py
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

st.set_page_config(page_title="FORESIGHT — NorthBay Living", layout="wide", page_icon="📦")


@st.cache_data
def load_data():
    weekly = pd.read_csv(PROC / "weekly_analysis_ready.csv", parse_dates=["week_start"])
    forecast = pd.read_csv(PROC / "forecast_future.csv", parse_dates=["week_start"])
    risk = pd.read_csv(PROC / "risk_scored.csv")
    return weekly, forecast, risk


def empty_state(msg):
    st.info(msg)


try:
    weekly, forecast, risk = load_data()
except FileNotFoundError:
    st.error("No processed data found. Run `python src/pipeline.py`, `src/forecast.py`, "
             "and `src/risk.py` first to generate the dataset this dashboard reads.")
    st.stop()

st.title("📦 FORESIGHT — Demand & Inventory Intelligence")
st.caption("NorthBay Living · Planning Dashboard · refreshed from the latest pipeline run")

# ---------------------------------------------------------------- sidebar --
st.sidebar.header("Filters")
categories = sorted(weekly["category"].dropna().unique())
sel_categories = st.sidebar.multiselect("Category", categories, default=categories)

sku_options = sorted(risk[risk["category"].isin(sel_categories)]["sku_id"].unique())
if not sku_options:
    empty_state("No SKUs match the selected category filter.")
    st.stop()
sel_sku = st.sidebar.selectbox("SKU (for the detail chart)", sku_options)

quadrant_filter = st.sidebar.multiselect(
    "Risk quadrant", sorted(risk["risk_quadrant"].unique()),
    default=sorted(risk["risk_quadrant"].unique())
)

risk_f = risk[risk["category"].isin(sel_categories) & risk["risk_quadrant"].isin(quadrant_filter)]

# --------------------------------------------------------------- KPI row --
c1, c2, c3, c4 = st.columns(4)
c1.metric("SKUs in view", f"{len(risk_f):,}")
c2.metric("Sales at risk (₹)", f"{risk_f['sales_at_risk_inr'].sum():,.0f}")
c3.metric("Capital locked (₹)", f"{risk_f['capital_locked_inr'].sum():,.0f}")
c4.metric("Reorder-now SKUs", f"{(risk_f['risk_quadrant'] == 'Reorder Now').sum():,}")

st.divider()

# ----------------------------------------------------------- decisioning --
st.subheader("Decisioning view — stockout vs overstock risk")
if risk_f.empty:
    empty_state("No SKUs to plot for the current filters.")
else:
    fig = px.scatter(
        risk_f, x="overstock_risk", y="stockout_risk", size="value_at_stake_inr",
        color="risk_quadrant", hover_name="sku_id",
        hover_data={"category": True, "recommended_action": True,
                    "value_at_stake_inr": ":,.0f", "overstock_risk": False, "stockout_risk": False},
        color_discrete_map={
            "Reorder Now": "#d94f4f", "Markdown / Clear": "#6a5acd",
            "Watch / Volatile": "#e0a72a", "Healthy": "#3c9d5c",
        },
        labels={"overstock_risk": "Overstock risk →", "stockout_risk": "Stockout risk ↑"},
    )
    fig.add_vline(x=0.5, line_dash="dot", line_color="gray")
    fig.add_hline(y=0.5, line_dash="dot", line_color="gray")
    fig.update_layout(height=480)
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# --------------------------------------------------------- reorder table --
left, right = st.columns([3, 2])
with left:
    st.subheader("Prioritised action list")
    if risk_f.empty:
        empty_state("Nothing to action for the current filters.")
    else:
        show = risk_f.sort_values("value_at_stake_inr", ascending=False)[
            ["sku_id", "category", "risk_quadrant", "recommended_action",
             "on_hand_units", "forecast_demand_horizon", "value_at_stake_inr"]
        ].rename(columns={
            "risk_quadrant": "Risk", "recommended_action": "Action",
            "on_hand_units": "On hand", "forecast_demand_horizon": "Forecast demand (6wk)",
            "value_at_stake_inr": "₹ at stake",
        })
        st.dataframe(show, use_container_width=True, height=420)

with right:
    st.subheader("Risk mix")
    counts = risk_f["risk_quadrant"].value_counts().reset_index()
    counts.columns = ["Quadrant", "SKUs"]
    fig2 = px.pie(counts, names="Quadrant", values="SKUs", hole=0.5,
                  color="Quadrant",
                  color_discrete_map={
                      "Reorder Now": "#d94f4f", "Markdown / Clear": "#6a5acd",
                      "Watch / Volatile": "#e0a72a", "Healthy": "#3c9d5c",
                  })
    fig2.update_layout(height=420, showlegend=True)
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ------------------------------------------------------------- SKU chart --
st.subheader(f"Forecast vs actual — {sel_sku}")
hist = weekly[weekly["sku_id"] == sel_sku].sort_values("week_start").tail(26)
fut = forecast[forecast["sku_id"] == sel_sku].sort_values("week_start")

if hist.empty:
    empty_state("No history found for this SKU.")
else:
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=hist["week_start"], y=hist["units_sold"],
                               mode="lines+markers", name="Actual demand", line=dict(color="#333")))
    if not fut.empty:
        fig3.add_trace(go.Scatter(x=fut["week_start"], y=fut["forecast"],
                                   mode="lines+markers", name="Forecast", line=dict(color="#6a5acd")))
        fig3.add_trace(go.Scatter(
            x=list(fut["week_start"]) + list(fut["week_start"])[::-1],
            y=list(fut["forecast_hi80"]) + list(fut["forecast_lo80"])[::-1],
            fill="toself", fillcolor="rgba(106,90,205,0.15)", line=dict(color="rgba(0,0,0,0)"),
            name="80% interval", showlegend=True,
        ))
    fig3.update_layout(height=420, xaxis_title="Week", yaxis_title="Units")
    st.plotly_chart(fig3, use_container_width=True)

st.caption("Data refreshed from the FORESIGHT pipeline · backtest results in reports/backtest_results.json")
