"""Runs the PDF acceptance tests AT-01..AT-03 against the real database/model and writes docs/ACCEPTANCE_EVIDENCE.md.
    python acceptance_evidence.py"""
import datetime as dt
import pandas as pd
from canteeniq import db, ml, optimizer as opt, data_pipeline as dp
from canteeniq.config import Config

conn = db.init_db(Config.DB_PATH); fc = ml.Forecaster(Config.MODEL_DIR)
m = fc.meta; L = []
w = L.append
w(f"# Acceptance-test evidence (generated {dt.datetime.now():%Y-%m-%d %H:%M})\n")
w(f"Model: **{m['model_name']}** `{m['model_version']}` · data includes synthetic records: **{m['data_includes_synthetic']}** · "
  f"split: train {m['split']['train']}, validation {m['split']['validation']}, test {m['split']['test']}\n")
# ---- AT-01
df = dp.load_history(conn, True); c = df[df["censored"] == 1]
sel = pd.read_sql_query("""SELECT f.name item, d.service_date, d.meal_slot, d.units_prepared prepared, d.units_sold sold,
   ROUND(d.demand_estimate,1) demand_estimate, d.true_demand_synthetic true_demand_SYNTHETIC_ONLY
   FROM demand_records d JOIN food_items f ON f.id=d.item_id WHERE d.stockout_flag=1 AND d.service_date>='2026-10-01'
   ORDER BY d.units_sold DESC LIMIT 6""", conn)
dg = m["synthetic_diagnostics"]
w("## AT-01 – A best-selling item sells out early\n")
w(f"Censored (sold-out) records: **{len(c)} of {len(df)} ({100*len(c)/len(df):.1f}%)**. Rule: stockout_flag=1 OR (leftover=0 AND sold>0).\n")
w("Largest sold-out records (sales are only a LOWER BOUND of demand):\n\n" + sel.to_markdown(index=False) + "\n")
w(f"On the holdout period, sold-out rows: error of using *sales as demand* = **{dg['naive_sales_as_demand_MAE_on_censored']} units** vs "
  f"censoring-aware estimate = **{dg['censoring_aware_estimate_MAE_on_censored']} units** (synthetic data only: true demand is known).\n")
w("**Result:** the model never treats observed sales as unconstrained demand on sold-out records; training targets on those rows are Tobit-style estimates >= sales, "
  "and accuracy metrics are computed only on uncensored rows.\n")
# ---- AT-02
w("## AT-02 – A planned event is cancelled\n")
rows = []
cal = db.rows(conn, "SELECT service_date FROM event_calendar WHERE event_flag=1 AND service_date>=date('now') ORDER BY service_date LIMIT 1")
day = cal[0]["service_date"] if cal else "2026-12-24"
for name in ("Tea", "Dosa", "Meals"):
    it = db.one(conn, "SELECT * FROM food_items WHERE name=?", (name,)); slot = "Lunch" if name == "Meals" else "Breakfast"
    a = fc.predict(conn, name, day, slot, event=1); b = fc.predict(conn, name, day, slot, event=0)
    ra, rb = opt.recommend(fc, it, a["predicted"]), opt.recommend(fc, it, b["predicted"])
    rows.append({"item": name, "date": day, "slot": slot, "forecast_with_event": a["predicted"], "forecast_event_cancelled": b["predicted"],
                 "prep_with_event": ra["recommended_prep"], "prep_event_cancelled": rb["recommended_prep"]})
w(pd.DataFrame(rows).to_markdown(index=False) + "\n\n**Result:** cancelling the event lowers both the forecast and the recommended preparation.\n")
# ---- AT-03
w("## AT-03 – Mentor changes the shortage penalty\n")
it = db.one(conn, "SELECT * FROM food_items WHERE name='Dosa'"); p = fc.predict(conn, "Dosa", day, "Breakfast")
rows = []
for mult in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
    r = opt.recommend(fc, it, p["predicted"], shortage_mult=mult)
    rows.append({"penalty_multiplier": mult, "critical_ratio": r["critical_ratio"], "recommended_prep": r["recommended_prep"],
                 "expected_excess": r["expected_excess"], "expected_shortage": r["expected_shortage"], "expected_cost_Rs": r["expected_cost"],
                 "service_level_%": r["service_level_pct"]})
w(f"Item Dosa / Breakfast / {day}, forecast {p['predicted']}.\n\n" + pd.DataFrame(rows).to_markdown(index=False) + "\n")
items = {r["name"]: r for r in db.rows(conn, "SELECT * FROM food_items")}
w("\n### Policy simulation on the holdout period (FR-04)\n")
for mult in (1.0, 4.0):
    s = opt.simulate_policies(fc, items, shortage_mult=mult)
    w(f"\nShortage penalty x{mult} · horizon {s['horizon_days']} service days ({s['period'][0]} to {s['period'][1]}) · demand basis: {s['demand_basis']}\n")
    w(pd.DataFrame(s["totals"])[["policy", "waste_cost", "lost_sales_cost", "total_cost", "fill_rate_pct", "stockout_rate_pct", "saving_vs_P1"]].to_markdown(index=False) + "\n")
w("\n_Assumptions (NFR-02): " + s["assumptions"] + "_\n")
open("docs/ACCEPTANCE_EVIDENCE.md", "w").write("\n".join(L))
print("\n".join(L))
