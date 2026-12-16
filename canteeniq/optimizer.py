"""Transparent preparation optimiser (newsvendor / critical-ratio method), policy simulation, scenarios.

MATHS (plain language)
  Co  = cost of ONE extra unit that is NOT sold  = prep_cost x (0.5 + 0.5 x min(1, perishability/0.30))
        (the more perishable, the less of the cost can be recovered; at most 50% is recovered)
  Cu  = cost of ONE unit of demand we cannot serve = (selling_price - prep_cost) lost margin + shortage_penalty
  CR  = Cu / (Cu + Co)   <- 'critical ratio': the service level that minimises expected cost
  Q*  = the CR-quantile of the demand distribution (forecast x validation residual ratios)
  Safety rule (NFR-01): never plan above the 95th percentile of demand, never above capacity.
  Prepare = Q* - usable stock in hand (>= 0, <= capacity).
"""
import json
import numpy as np
import pandas as pd

ASSUMPTIONS = ("Costs per unit: Co = prep_cost x recovery factor (perishability-based); Cu = lost margin + shortage penalty. "
               "Demand uncertainty = forecast x empirical validation residual ratios. Salvage/carry-over beyond the recovery "
               "factor is ignored. Stock is assumed usable at this service and within its shelf life (manager responsibility; "
               "no food-safety judgement is made). Savings are expected values over the stated horizon, not guarantees.")


def unit_costs(item, shortage_mult=1.0, cost_mult=1.0, perish_override=None):
    cost = float(item["prep_cost"]) * cost_mult
    per = float(item["perishability"]) if perish_override is None else float(perish_override)
    co = cost * (0.5 + 0.5 * min(1.0, per / 0.30))
    cu = max(float(item["selling_price"]) - cost, 0.0) + float(item["shortage_penalty"]) * shortage_mult
    cr = cu / (cu + co) if (cu + co) > 0 else 0.5
    return co, cu, cr


def evaluate_quantity(S, q, co, cu):
    excess = float(np.mean(np.maximum(q - S, 0)))
    short = float(np.mean(np.maximum(S - q, 0)))
    return {"expected_excess": round(excess, 2), "expected_shortage": round(short, 2),
            "expected_cost": round(co * excess + cu * short, 2), "service_level_pct": round(float(np.mean(S <= q)) * 100, 1),
            "waste_cost": round(co * excess, 2), "lost_sales_cost": round(cu * short, 2)}


def recommend(fc, item, pred, stock=0.0, horizon=1, shortage_mult=1.0, cost_mult=1.0, cap_mult=1.0,
              demand_mult=1.0, perish_override=None, override_qty=None):
    co, cu, cr = unit_costs(item, shortage_mult, cost_mult, perish_override)
    S = fc.samples(item["name"], pred * demand_mult, horizon)
    cap = max(1, int(item["capacity"] * cap_mult))
    q_cr, q95 = float(np.quantile(S, cr)), float(np.quantile(S, 0.95))
    target = min(q_cr, q95)
    total = int(round(target))
    prep = int(min(cap, max(0, total - int(stock))))
    eff = int(stock) + prep
    ev = evaluate_quantity(S, eff, co, cu)
    notes = [f"Critical ratio = {cr:.2f}: a missed sale costs Rs {cu:.2f}/unit vs Rs {co:.2f}/unit for an unsold unit, "
             f"so the plan targets a {cr*100:.0f}% chance of covering demand.",
             f"Forecast mean {pred*demand_mult:.0f}; the {cr*100:.0f}th-percentile demand is {q_cr:.0f} units "
             f"({'above' if q_cr > pred*demand_mult else 'below'} the mean because "
             f"{'shortages cost more than waste' if cr > .5 else 'waste costs more than shortages'})."]
    if q_cr > q95:
        notes.append(f"Safety rule applied: capped at the 95th-percentile demand ({q95:.0f}) to limit over-production of perishable food.")
    if stock > 0:
        notes.append(f"{int(stock)} units already in stock are subtracted from the target of {total}.")
    capped = (total - int(stock)) > cap
    if capped:
        notes.append(f"Preparation capacity ({cap}) is the binding limit - the target of {total} cannot be fully reached.")
    out = {"item": item["name"], "predicted_demand": round(pred * demand_mult, 1), "target_level": total,
           "recommended_prep": prep, "available_stock": int(stock), "capacity": cap, "capacity_binding": bool(capped),
           "demand_p10": round(float(np.quantile(S, .1)), 1), "demand_p90": round(float(np.quantile(S, .9)), 1),
           "co": round(co, 2), "cu": round(cu, 2), "critical_ratio": round(cr, 3), **ev, "explanation": notes,
           "assumptions": ASSUMPTIONS}
    if override_qty is not None:
        ovr = evaluate_quantity(S, int(stock) + int(override_qty), co, cu)
        out["override"] = {"qty": int(override_qty), **ovr,
                           "cost_difference_vs_recommendation": round(ovr["expected_cost"] - ev["expected_cost"], 2)}
    return out


def simulate_policies(fc, items, shortage_mult=1.0, cost_mult=1.0, perish_override=None):
    """FR-04: replay the HOLDOUT (test) period under three preparation policies and total the costs.
      P1 'Repeat last week'   - prepare what was prepared on the same weekday a week earlier (a common habit)
      P2 'Forecast mean'      - prepare the model's point forecast
      P3 'Cost-optimal'       - prepare the critical-ratio quantile (this project's optimiser)
    Demand basis: hidden TRUE demand when the data are synthetic; otherwise the censoring-adjusted estimate."""
    tp = fc.bundle["test_predictions"].copy()
    if tp.empty:
        raise ValueError("No test predictions stored - retrain the model.")
    synth = bool(tp["true_demand"].notna().all())
    tp["D"] = tp["true_demand"] if synth else tp["target"]
    rows = []
    for it, g in tp.groupby("item"):
        item = items[it]
        co, cu, cr = unit_costs(item, shortage_mult, cost_mult, perish_override)
        r = fc.bundle["ratios"].get(it, fc.bundle["all_ratios"])
        qcr, q95 = np.quantile(r, cr), np.quantile(r, 0.95)
        cap = item["capacity"]
        P = {"P1 Repeat last week": np.minimum(g["prepared_lag7"].round(), cap),
             "P2 Forecast mean": np.minimum(g["pred"].round(), cap),
             "P3 Cost-optimal (CR quantile)": np.minimum((g["pred"] * min(qcr, q95)).round(), cap)}
        for pol, q in P.items():
            D = g["D"].to_numpy(); q = q.to_numpy()
            ex, sh = np.maximum(q - D, 0), np.maximum(D - q, 0)
            rows.append({"policy": pol, "item": it, "days": int(g["date"].nunique()), "demand": float(D.sum()),
                         "prepared": float(q.sum()), "waste_units": float(ex.sum()), "lost_units": float(sh.sum()),
                         "waste_cost": float((ex * co).sum()), "lost_sales_cost": float((sh * cu).sum()),
                         "stockout_rate_pct": float((sh > 0).mean() * 100)})
    d = pd.DataFrame(rows)
    tot = d.groupby("policy").agg(waste_units=("waste_units", "sum"), lost_units=("lost_units", "sum"),
                                  waste_cost=("waste_cost", "sum"), lost_sales_cost=("lost_sales_cost", "sum"),
                                  demand=("demand", "sum")).reset_index()
    so = d.assign(w=d["stockout_rate_pct"]).groupby("policy")["w"].mean().rename("stockout_rate_pct")
    tot = tot.merge(so, on="policy")
    tot["total_cost"] = tot["waste_cost"] + tot["lost_sales_cost"]
    tot["fill_rate_pct"] = 100 * (1 - tot["lost_units"] / tot["demand"])
    base = float(tot.loc[tot["policy"].str.startswith("P1"), "total_cost"].iloc[0])
    tot["saving_vs_P1"] = base - tot["total_cost"]
    horizon = int(tp["date"].nunique())
    return {"horizon_days": horizon, "period": [tp["date"].min().strftime("%Y-%m-%d"), tp["date"].max().strftime("%Y-%m-%d")],
            "demand_basis": ("hidden synthetic true demand (data are synthetic)" if synth else "censoring-adjusted demand estimate"),
            "totals": tot.round(2).to_dict("records"), "by_item": d.round(2).to_dict("records"),
            "params": {"shortage_mult": shortage_mult, "cost_mult": cost_mult, "perishability_override": perish_override},
            "assumptions": ASSUMPTIONS + f" Horizon: {horizon} service days of the holdout period; all 20 item/slot series."}


def run_scenario(fc, conn, item, date, slot, scen, stock=0.0):
    """Compare BASE forecast+recommendation with a SIMULATED what-if. Everything returned is marked simulated."""
    base_p = fc.predict(conn, item["name"], date, slot)
    base = recommend(fc, item, base_p["predicted"], stock, base_p["horizon_days"])
    sp = fc.predict(conn, item["name"], date, slot, event=scen.get("event"), weather=scen.get("weather"))
    sim = recommend(fc, item, sp["predicted"], stock, sp["horizon_days"],
                    shortage_mult=scen.get("shortage_mult", 1.0), cost_mult=1 + scen.get("cost_pct", 0) / 100,
                    cap_mult=1 + scen.get("capacity_pct", 0) / 100, demand_mult=1 + scen.get("demand_pct", 0) / 100)
    return {"SIMULATED": True, "label": "SIMULATED RESULT - what-if only, not a forecast of record",
            "scenario": scen, "base": {**base, "weather": base_p["weather"], "event_flag": base_p["event_flag"]},
            "simulated": {**sim, "weather": sp["weather"], "event_flag": sp["event_flag"]},
            "delta": {"predicted_demand": round(sim["predicted_demand"] - base["predicted_demand"], 1),
                      "recommended_prep": sim["recommended_prep"] - base["recommended_prep"],
                      "expected_cost": round(sim["expected_cost"] - base["expected_cost"], 2)}}
