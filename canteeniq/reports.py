"""Report builders + CSV / Excel / PDF export."""
import io
import pandas as pd
from . import db as dbm
from .data_pipeline import load_history, reconciliation_ledger
from .analytics import waste_summary
from .optimizer import recommend

KINDS = {"daily": "Daily Report", "weekly": "Weekly Report", "monthly": "Monthly Report",
         "forecast": "Demand Forecast Report", "waste": "Waste Analysis Report",
         "inventory": "Inventory Report", "preparation": "Preparation Recommendation Report"}
SYNTH_NOTE = "Data origin note: this report may include SYNTHETIC demonstration records. They are not real canteen observations."


def _period(conn, days):
    df = load_history(conn, True)
    if df.empty:
        return df
    return df[df["date"] > df["date"].max() - pd.Timedelta(days=days)]


def _summ(df):
    if df.empty:
        return pd.DataFrame(columns=["item", "prepared", "sold", "leftover", "waste_pct", "stockout_days"])
    g = df.groupby("item").agg(prepared=("prepared", "sum"), sold=("sold", "sum"), leftover=("leftover", "sum"),
                               stockout_days=("censored", "sum")).reset_index()
    g["waste_pct"] = (100 * g["leftover"] / g["prepared"].clip(lower=1)).round(2)
    return g


def build(conn, fc, kind, date=None):
    if kind not in KINDS:
        raise ValueError("Unknown report type")
    notes = [SYNTH_NOTE]
    if kind in ("daily", "weekly", "monthly"):
        days = {"daily": 1, "weekly": 7, "monthly": 30}[kind]
        df = load_history(conn, True)
        if df.empty:
            return KINDS[kind], pd.DataFrame(), ["No data available."]
        end = pd.Timestamp(date) if date else df["date"].max()
        sub = df[(df["date"] <= end) & (df["date"] > end - pd.Timedelta(days=days))]
        t = _summ(sub)
        notes.append(f"Period: {(end - pd.Timedelta(days=days-1)).date()} to {end.date()} ({days} day(s)). 'stockout_days' = censored records.")
        return KINDS[kind], t, notes
    if kind == "waste":
        w = waste_summary(conn)
        t = pd.DataFrame(w["items"])
        notes += [w.get("cost_note", "")] + w["suggestions"]
        return KINDS[kind], t, notes
    if kind == "inventory":
        t = pd.DataFrame(dbm.rows(conn, """SELECT f.name item, i.current_stock, i.reorder_level, i.updated_at,
            CASE WHEN NOT EXISTS(SELECT 1 FROM inventory_transactions t WHERE t.item_id=i.item_id) THEN 'Untracked' WHEN i.current_stock<=0 THEN 'Out' WHEN i.current_stock<=i.reorder_level THEN 'Low' ELSE 'OK' END status
            FROM inventory i JOIN food_items f ON f.id=i.item_id ORDER BY f.name"""))
        led = reconciliation_ledger(load_history(conn, True))
        notes.append(f"Records failing prepared = sold + leftover (+other disposal): {int(led['unreconciled'].sum()) if len(led) else 0}")
        return KINDS[kind], t, notes
    if not fc.ready:
        raise RuntimeError("Train the model first.")
    df = load_history(conn, True)
    tgt = (pd.Timestamp(date) if date else df["date"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    rows, mult = [], float(dbm.get_settings(conn)["shortage_penalty_multiplier"])
    for it in dbm.rows(conn, "SELECT * FROM food_items WHERE active=1"):
        stock = (dbm.one(conn, "SELECT current_stock s FROM inventory WHERE item_id=?", (it["id"],)) or {"s": 0})["s"]
        for slot in ("Breakfast", "Lunch"):
            try:
                p = fc.predict(conn, it["name"], tgt, slot)
            except Exception:
                continue
            if kind == "forecast":
                rows.append({"date": tgt, "item": it["name"], "meal_slot": slot, "predicted": p["predicted"], "lower_80": p["lower"],
                             "upper_80": p["upper"], "model": p["model_name"], "version": p["model_version"]})
            else:
                r = recommend(fc, it, p["predicted"], stock, p["horizon_days"], mult)
                rows.append({"date": tgt, "item": it["name"], "meal_slot": slot, "predicted": r["predicted_demand"],
                             "recommended_prep": r["recommended_prep"], "stock": r["available_stock"],
                             "expected_excess": r["expected_excess"], "expected_shortage": r["expected_shortage"],
                             "expected_cost_Rs": r["expected_cost"], "critical_ratio": r["critical_ratio"]})
    notes.append(f"Forecast model: {fc.meta['model_name']} {fc.meta['model_version']}. Intervals are empirical 80% ranges.")
    if kind == "preparation":
        notes.append("Recommendations are decision support under stated cost assumptions; the manager may override them.")
    return KINDS[kind], pd.DataFrame(rows), notes


def to_csv(title, df, notes):
    buf = io.StringIO()
    for n in [title] + notes:
        buf.write("# " + n + "\n")
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def to_excel(title, df, notes):
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        (df if len(df) else pd.DataFrame({"info": ["no data"]})).to_excel(w, sheet_name="Report", index=False, startrow=len(notes) + 2)
        ws = w.sheets["Report"]
        ws["A1"] = title
        for i, n in enumerate(notes):
            ws.cell(row=i + 2, column=1, value=n)
    return out.getvalue()


def to_pdf(title, df, notes):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=24, rightMargin=24, topMargin=24, bottomMargin=24)
    st = getSampleStyleSheet()
    els = [Paragraph(f"CanteenIQ - {title}", st["Title"])]
    for n in notes:
        els.append(Paragraph(str(n).replace("&", "&amp;").replace("<", "&lt;"), st["BodyText"]))
    els.append(Spacer(1, 10))
    if len(df):
        d = df.head(120).round(2)
        data = [list(d.columns)] + d.astype(str).values.tolist()
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f2a43")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, -1), 7), ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")])]))
        els.append(t)
        if len(df) > 120:
            els.append(Paragraph(f"... {len(df)-120} more rows (see CSV/Excel export).", st["BodyText"]))
    else:
        els.append(Paragraph("No data available for this report.", st["BodyText"]))
    doc.build(els)
    return buf.getvalue()
