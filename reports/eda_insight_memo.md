# FORESIGHT — Data Quality & EDA Insight Memo

**Client:** NorthBay Living · **Prepared by:** Zidio Data Science & Analytics Team · **Engagement:** Project FORESIGHT

---

## 1. Data quality — what we found and how we handled it

The four raw extracts (`sales_daily`, `sku_master`, `calendar`, `inventory_snapshots`) contained the kind of
issues we'd expect from a real client's spreadsheet exports. All were handled in code inside `src/pipeline.py`,
not by hand, so the fix re-runs identically every time.

| Issue found | Where | How it was handled |
|---|---|---|
| Inconsistent category casing (`FURNITURE`, `decor`, `Bedding`) | `sku_master` | Standardised to Title Case |
| Duplicate SKU rows (export re-pull) | `sku_master` | Dropped, kept first occurrence — 4 rows removed |
| Missing subcategory | `sku_master` | Filled with a category-level fallback label |
| Duplicate sku-date sales rows | `sales_daily` | Dropped — 732 rows removed |
| Negative `units_sold` (return/adjustment noise) | `sales_daily` | Floored at 0 rather than dropped, to preserve the sales-date record |
| Missing `revenue` | `sales_daily` | Recomputed as `units_sold × unit_price` |
| Missing `lead_time_days` | `inventory_snapshots` | Filled with the SKU's own median lead time (global median as fallback) |

None of these issues were large enough to distort the totals materially, but left uncleaned they would have
inflated demand counts (duplicates), broken revenue-based prioritisation (missing revenue), and produced
unreliable lead-time assumptions in the risk model. The full machine-readable log is in
`data/processed/data_quality_log.json`.

## 2. Demand patterns

**Scale.** ~200 active SKUs across 4 categories generated roughly ₹10.4 crore in modelled revenue over the
two-year history, concentrated in **Small Appliances** (₹3.36cr) and **Furniture** (₹2.69cr), with **Decor**
(₹2.41cr) and **Bedding** (₹1.92cr) behind.

**Seasonality is real and material.** Average weekly units peak sharply in **March** (~62.5 units/SKU-week,
spring clearance) and **November** (~54.9, Black Friday/Cyber Monday), against a **July–September** trough
(~34–36). Holiday weeks run ~40% above non-holiday weeks (58.4 vs 41.7 average units). This is exactly the
pattern a seasonal-naive baseline is designed to capture — and exactly why it's the right bar for a model to
clear, rather than a random split.

**Promotions work, and the effect is quantifiable.** SKU-weeks on promotion sell **~1.9x** the units of
non-promoted weeks (77.4 vs 40.0 average). This justifies including `promo_flag` as a model feature rather than
treating promotions as noise.

**Top movers vs. the long tail.** The five best-selling SKUs (e.g. SKU0013, SKU0007, SKU0119) each moved
7,500–8,800 units over the full history — multiples of the median SKU. Demand is long-tailed, as is typical in
D2C home goods, which is part of why a single global average would badly mis-forecast most of the catalogue and
per-SKU modelling features (lags, rolling stats) matter more than category-level trends alone.

**A handful of SKUs are genuinely slow movers.** Four SKUs sold fewer than 50 units combined in the most
recent 12 weeks (as low as 23 units) — these are exactly the markdown/clear candidates the risk layer is
built to surface, not SKUs a planner would catch by eyeballing a spreadsheet of 200 rows.

## 3. Three business-relevant insights for NorthBay

1. **Seasonal peaks are large and predictable enough to plan against.** The March and November demand
   spikes are not noise — they recur at the same scale every year in the data. Reorder timing should be
   anchored to these windows rather than reacting after a stockout has already happened.
2. **Promotions roughly double demand, so promo-week inventory needs a different reorder trigger than a
   normal week.** Using the same reorder point year-round is very likely why the ops team has seen stockouts
   coincide with sale events specifically.
3. **A small number of SKUs are quietly tying up capital.** The slow movers aren't obvious from revenue
   alone (they still generate some revenue) — they only show up when compared against how much stock is
   sitting on hand relative to what's actually selling, which is precisely what the overstock-risk score in
   Section 08 of the engagement brief is designed to catch.

## 4. Implications for modelling (Week 2–3)

- Use **WAPE** as the primary metric — several SKUs have low, near-zero-week volume where MAPE would explode.
- Seasonal-naive baseline should reference a **short lag (4 weeks)**, not a 52-week lag, given most SKUs don't
  yet have two full years of stable history from launch.
- `promo_flag`, `is_holiday_week`, and `month` are worth including as features given the lift observed above.
- Category-level pooling may help the four low-volume SKUs, where per-SKU lag features will be sparse.

*Charts referenced in the client-facing walkthrough are rendered in the planning dashboard (`app/dashboard.py`)
and the executive readout deck.*
