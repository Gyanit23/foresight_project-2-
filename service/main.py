"""
Project FORESIGHT - Scoring Service (D6)
Returns forecast + risk for a given SKU (or batch) from the latest pipeline outputs.

Run locally:  uvicorn service.main:app --reload --port 8000
Docs:         http://localhost:8000/docs
"""
from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

app = FastAPI(
    title="FORESIGHT Scoring Service",
    description="Returns demand forecast and stockout/overstock risk for NorthBay Living SKUs.",
    version="1.0",
)

_forecast_df = None
_risk_df = None


def _load():
    global _forecast_df, _risk_df
    if _forecast_df is None:
        fpath, rpath = PROC / "forecast_future.csv", PROC / "risk_scored.csv"
        if not fpath.exists() or not rpath.exists():
            raise RuntimeError(
                "Processed outputs not found. Run the pipeline first: "
                "python src/pipeline.py && python src/forecast.py && python src/risk.py"
            )
        _forecast_df = pd.read_csv(fpath, parse_dates=["week_start"])
        _risk_df = pd.read_csv(rpath)
    return _forecast_df, _risk_df


class SkuScore(BaseModel):
    sku_id: str
    category: Optional[str] = None
    forecast_next_weeks: List[float]
    forecast_weeks: List[str]
    forecast_demand_horizon: float
    stockout_risk: float
    overstock_risk: float
    risk_quadrant: str
    recommended_action: str
    value_at_stake_inr: float


class BatchRequest(BaseModel):
    sku_ids: List[str]


@app.get("/health")
def health():
    try:
        _load()
        return {"status": "ok"}
    except RuntimeError as e:
        return {"status": "not_ready", "detail": str(e)}


def _score_one(sku_id: str) -> SkuScore:
    forecast_df, risk_df = _load()
    f = forecast_df[forecast_df["sku_id"] == sku_id].sort_values("week_start")
    r = risk_df[risk_df["sku_id"] == sku_id]

    if f.empty or r.empty:
        raise HTTPException(status_code=404, detail=f"SKU '{sku_id}' not found. "
                                                      f"Check the sku_id — it must match an ingested SKU.")

    r0 = r.iloc[0]
    return SkuScore(
        sku_id=sku_id,
        category=r0.get("category"),
        forecast_next_weeks=[round(float(v), 2) for v in f["forecast"]],
        forecast_weeks=[str(w.date()) for w in f["week_start"]],
        forecast_demand_horizon=round(float(r0["forecast_demand_horizon"]), 2),
        stockout_risk=round(float(r0["stockout_risk"]), 3),
        overstock_risk=round(float(r0["overstock_risk"]), 3),
        risk_quadrant=str(r0["risk_quadrant"]),
        recommended_action=str(r0["recommended_action"]),
        value_at_stake_inr=round(float(r0["value_at_stake_inr"]), 2),
    )


@app.get("/score/{sku_id}", response_model=SkuScore)
def score_sku(sku_id: str):
    """Forecast + risk for a single SKU."""
    return _score_one(sku_id)


@app.post("/score/batch", response_model=List[SkuScore])
def score_batch(req: BatchRequest):
    """Forecast + risk for a batch of SKUs. Invalid SKUs are skipped, not fatal."""
    if not req.sku_ids:
        raise HTTPException(status_code=400, detail="sku_ids must be a non-empty list.")
    results = []
    for sid in req.sku_ids:
        try:
            results.append(_score_one(sid))
        except HTTPException:
            continue
    if not results:
        raise HTTPException(status_code=404, detail="None of the requested SKUs were found.")
    return results


@app.get("/skus")
def list_skus():
    """All SKU ids the service can score — useful for exploring the API."""
    _, risk_df = _load()
    return {"count": len(risk_df), "sku_ids": sorted(risk_df["sku_id"].unique().tolist())}
