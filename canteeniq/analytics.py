"""Analytics, waste intelligence, alerts and dashboard figures. Everything is computed from the database."""
import json
import numpy as np
import pandas as pd
from . import db as dbm
from .data_pipeline import load_history
from .optimizer import unit_costs, recommend


def _hist(conn):
    df = load_history(conn, True)
    return df


def analytics(conn, kind, item=None, slot=None, days=None):
    df = _hist(conn)
    if df.empty:
        return {"labels": [], "series": {}}
    if item:
        df = df[df["item"] == item]
    if slot:
        df = df[df["meal_slot"] == slot]
    if days:
        df = df[df["date"] >= df["date"].max() - pd.Timedelta(days=int(days))]
    r = lambda s: [round(float(x), 2) for x in s]
    if kind == "daily":
        g = df.groupby("service_date")[["sold", "prepared", "leftover"]].sum()
        return {"labels": list(g.index), "series": {"Sold": r(g["sold"]), "Prepared": r(g["prepared"]), "Leftover": r(g["leftover"])}}
    if kind == "monthly":
        g = df.assign(m=df["date"].dt.strftime("%Y-%m")).groupby("m")[["sold", "prepared", "leftover"]].sum()
        return {"labels": list(g.index), "series": {"Sold": r(g["sold"]), "Prepared": r(g["prepared"]), "Leftover": r(g["leftover"])}}
    if kind == "popularity":
        g = df.groupby("item")["sold"].sum().sort_values(ascending=False)
        return {"labels": list(g.index), "series": {"Units sold": r(g)}}
    if kind == "slot":
        g = df.groupby("meal_slot")[["sold", "prepared", "leftover"]].sum()
        return {"labels": list(g.index), "series": {"Sold": r(g["sold"]), "Prepared": r(g["prepared"]), "Leftover": r(g["leftover"])}}
    if kind in ("weekday", "exam", "event"):
        key = {"weekday": "day_type", "exam": "exam_flag", "event": "event_flag"}[kind]
        d = df.groupby([key, "date"])["sold"].sum().reset_index().groupby(key)["sold"].mean()
        names = {0: "No", 1: "Yes"}
        return {"labels": [names.get(k, str(k)) if kind != "weekday" else str(k) for k in d.index],
                "series": {"Avg daily units sold": r(d)}, "note": "Average total units sold per service day (sales; may under-state demand on stock-out days)."}
    if kind == "waste_trend":
        g = df.assign(m=df["date"].dt.strftime("%Y-%m")).groupby("m")[["leftover", "prepared"]].sum()
        return {"labels": list(g.index), "series": {"Waste %": r(100 * g["leftover"] / g["prepared"].clip(lower=1))}}
    raise ValueError("Unknown analytics type")


def waste_summary(conn, days=None):
    df = _hist(conn)
    if df.empty:
        return {"items": [], "totals": {}, "suggestions": []}
    if days:
        df = df[df["date"] >= df["date"].max() - pd.Timedelta(days=int(days))]
    items = {r["name"]: r for r in dbm.rows(conn, "SELECT * FROM food_items")}
    g = df.groupby("item").agg(prepared=("prepared", "sum"), sold=("sold", "sum"), leftover=("leftover", "sum"),
                               days=("date", "nunique")).reset_index()
    g["waste_pct"] = 100 * g["leftover"] / g["prepared"].clip(lower=1)
    g["waste_cost"] = [r.leftover * unit_costs(items[r.item])[0] for r in g.itertuples()]   # same Co as the optimizer
    thr = float(dbm.get_settings(conn)["waste_alert_pct"])
    g["risk"] = np.where(g["waste_pct"] >= thr, "High", np.where(g["waste_pct"] >= thr * 0.6, "Medium", "Low"))
    g = g.sort_values("waste_cost", ascending=False)
    recent = df[df["date"] >= df["date"].max() - pd.Timedelta(days=14)].groupby("item")[["leftover", "prepared"]].sum()
    earlier = df[df["date"] < df["date"].max() - pd.Timedelta(days=14)].groupby("item")[["leftover", "prepared"]].sum()
    sug = []
    for r in g.itertuples():
        rp = recent.loc[r.item] if r.item in recent.index else None
        if r.risk == "High":
            sug.append(f"{r.item}: waste is {r.waste_pct:.1f}% of preparation - use the Preparation Optimizer quantity instead of repeating last week's batch.")
        if rp is not None and r.item in earlier.index and rp["prepared"] > 0:
            now, before = rp["leftover"] / rp["prepared"], earlier.loc[r.item, "leftover"] / max(earlier.loc[r.item, "prepared"], 1)
            if now > before * 1.3 and now > 0.1:
                sug.append(f"{r.item}: waste in the last 14 days ({now*100:.1f}%) is clearly above its earlier average ({before*100:.1f}%) - review portion batches.")
    for slot, g2 in df.groupby("meal_slot"):
        pct = 100 * g2["leftover"].sum() / max(g2["prepared"].sum(), 1)
        sug.append(f"{slot} waste is {pct:.1f}% of preparation overall.")
    wk = df.groupby("day_type")[["leftover", "prepared"]].sum()
    if "Weekend" in wk.index and "Weekday" in wk.index:
        a, b = [100 * wk.loc[k, "leftover"] / max(wk.loc[k, "prepared"], 1) for k in ("Weekend", "Weekday")]
        if a > b * 1.2:
            sug.append(f"Weekend waste ({a:.1f}%) exceeds weekday waste ({b:.1f}%): demand drops at weekends, so reduce weekend batches.")
    tot = {"prepared": int(g["prepared"].sum()), "sold": int(g["sold"].sum()), "leftover": int(g["leftover"].sum()),
           "waste_pct": round(100 * g["leftover"].sum() / max(g["prepared"].sum(), 1), 2), "waste_cost": round(float(g["waste_cost"].sum()), 2)}
    return {"items": g.round(2).to_dict("records"), "totals": tot, "suggestions": sug[:12],
            "cost_note": "Estimated waste cost = leftover units x Co, the SAME per-unit waste cost the Preparation Optimizer uses: prep cost x (0.5 + 0.5 x min(1, perishability/0.30)). Less perishable items are assumed to recover part of their cost."}


def generate_alerts(conn, fc, target_date=None):
    """Rebuild the auto-generated alerts. Each alert stores a plain-language REASON."""
    conn.execute("DELETE FROM alerts WHERE resolved=0")
    items = dbm.rows(conn, "SELECT f.*, COALESCE(i.current_stock,0) AS stock, COALESCE(i.reorder_level,0) AS reorder "
                           "FROM food_items f LEFT JOIN inventory i ON i.item_id=f.id WHERE f.active=1")
    hist = _hist(conn)
    thr = float(dbm.get_settings(conn)["waste_alert_pct"])
    out = []

    def add(t, sev, it, msg, reason):
        if dbm.one(conn, "SELECT 1 x FROM alerts WHERE resolved=1 AND alert_type=? AND item_id=? AND message=?", (t, it["id"], msg)):
            return                                   # manager already resolved this exact alert
        conn.execute("INSERT INTO alerts(alert_type,severity,item_id,message,reason) VALUES(?,?,?,?,?)", (t, sev, it["id"], msg, reason))
        out.append(t)
    if hist.empty:
        conn.commit(); return 0
    last = hist["date"].max()
    target = pd.Timestamp(target_date) if target_date else last + pd.Timedelta(days=1)
    for it in items:
        h = hist[hist["item"] == it["name"]]
        tracked = dbm.one(conn, "SELECT 1 x FROM inventory_transactions WHERE item_id=?", (it["id"],))
        if tracked and it["stock"] <= it["reorder"] and it["reorder"] > 0:
            add("low_inventory", "warning" if it["stock"] > 0 else "critical", it, f"{it['name']}: low inventory ({it['stock']:.0f} left)",
                f"Stock {it['stock']:.0f} is at or below the reorder level {it['reorder']:.0f}.")
        r14 = h[h["date"] > last - pd.Timedelta(days=14)]
        if len(r14) and r14["prepared"].sum() > 0:
            w = 100 * r14["leftover"].sum() / r14["prepared"].sum()
            if w >= thr:
                add("high_waste", "warning", it, f"{it['name']}: waste {w:.1f}% in the last 14 days",
                    f"{int(r14['leftover'].sum())} of {int(r14['prepared'].sum())} prepared units were left over (alert threshold {thr:.0f}%).")
        if not fc.ready:
            continue
        for slot in ("Breakfast", "Lunch"):
            if h[h["meal_slot"] == slot].empty:
                continue
            try:
                p = fc.predict(conn, it["name"], target.strftime("%Y-%m-%d"), slot)
            except Exception:
                continue
            rec = recommend(fc, it, p["predicted"], it["stock"], p["horizon_days"], shortage_mult=float(dbm.get_settings(conn)["shortage_penalty_multiplier"]))
            hs = h[h["meal_slot"] == slot]
            base = hs[hs["date"] > last - pd.Timedelta(days=28)]["sold"].mean()
            tag = f"{it['name']} ({slot}, {target.date()})"
            if rec["capacity_binding"] or p["predicted"] >= 0.9 * it["capacity"]:
                add("high_demand_risk", "critical", it, f"{tag}: demand near capacity",
                    f"Forecast {p['predicted']:.0f} vs capacity {it['capacity']}; the plan cannot cover the upper range ({rec['demand_p90']:.0f}).")
            elif rec["expected_shortage"] > 0.08 * max(p["predicted"], 1):
                add("possible_shortage", "warning", it, f"{tag}: possible shortage",
                    f"Expected shortage {rec['expected_shortage']:.1f} units even with the recommended quantity {rec['target_level']}.")
            last_prep = hs.iloc[-1]["prepared"]
            if last_prep > rec["demand_p90"] * 1.1:
                add("excess_preparation", "info", it, f"{tag}: last preparation looks too high",
                    f"Last prepared {int(last_prep)} units, above the 90th-percentile forecast {rec['demand_p90']:.0f}.")
            if pd.notna(base) and base > 5 and abs(p["predicted"] - base) / base > 0.30:
                add("unusual_change", "warning", it, f"{tag}: unusual demand change",
                    f"Forecast {p['predicted']:.0f} differs by {100*(p['predicted']-base)/base:+.0f}% from the last-28-day average {base:.0f}.")
    conn.commit()
    return len(out)


def dashboard(conn, fc, days=30):
    df = _hist(conn)
    s = dbm.get_settings(conn)
    n_items = dbm.one(conn, "SELECT COUNT(*) c FROM food_items WHERE active=1")["c"]
    origin = dbm.rows(conn, "SELECT data_origin, COUNT(*) c FROM demand_records GROUP BY data_origin")
    res = {"items": n_items, "origins": origin, "model": None, "days": days}
    if not df.empty:
        w = waste_summary(conn, days)
        res.update({"window": [(df["date"].max() - pd.Timedelta(days=days)).strftime("%Y-%m-%d"), df["date"].max().strftime("%Y-%m-%d")],
                    "prepared": w["totals"]["prepared"], "sold": w["totals"]["sold"], "leftover": w["totals"]["leftover"],
                    "waste_pct": w["totals"]["waste_pct"], "waste_cost": w["totals"]["waste_cost"],
                    "top_waste": w["items"][:3], "insights": w["suggestions"][:5]})
        c = df[df["date"] >= df["date"].max() - pd.Timedelta(days=days)]
        res["censored_pct"] = round(float(c["censored"].mean() * 100), 1)
        res["last_record_date"] = df["date"].max().strftime("%Y-%m-%d")
    res["inventory"] = dbm.rows(conn, """SELECT f.name, i.current_stock, i.reorder_level,
        CASE WHEN NOT EXISTS(SELECT 1 FROM inventory_transactions t WHERE t.item_id=i.item_id) THEN 'Untracked' WHEN i.current_stock<=0 THEN 'Out' WHEN i.current_stock<=i.reorder_level THEN 'Low' ELSE 'OK' END status
        FROM inventory i JOIN food_items f ON f.id=i.item_id WHERE f.active=1 ORDER BY f.name""")
    res["alerts"] = dbm.rows(conn, "SELECT a.*, f.name item FROM alerts a LEFT JOIN food_items f ON f.id=a.item_id WHERE resolved=0 ORDER BY CASE severity WHEN 'critical' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END LIMIT 8")
    if fc.ready:
        m = fc.meta
        res["model"] = {"name": m["model_name"], "version": m["model_version"], "test_wape": m["comparison"][m["model_name"]]["test"]["WAPE"]}
        if not df.empty:
            tgt = df["date"].max() + pd.Timedelta(days=1)
            fr = []
            for it in dbm.rows(conn, "SELECT * FROM food_items WHERE active=1"):
                tot = 0; sh = 0
                for slot in ("Breakfast", "Lunch"):
                    try:
                        p = fc.predict(conn, it["name"], tgt.strftime("%Y-%m-%d"), slot)
                    except Exception:
                        continue
                    tot += p["predicted"]
                    stock = dbm.one(conn, "SELECT current_stock FROM inventory WHERE item_id=?", (it["id"],)) or {"current_stock": 0}
                    rec = recommend(fc, it, p["predicted"], stock["current_stock"], p["horizon_days"], float(s["shortage_penalty_multiplier"]))
                    sh += rec["expected_shortage"]
                fr.append({"item": it["name"], "predicted": round(tot, 1), "expected_shortage": round(sh, 1),
                           "shortage_risk": "High" if sh > 0.08 * max(tot, 1) else ("Medium" if sh > 0.04 * max(tot, 1) else "Low")})
            res["forecast_date"] = tgt.strftime("%Y-%m-%d"); res["forecast"] = fr
    return res
