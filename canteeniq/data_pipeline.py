"""Validation, import, censoring logic and leakage-safe feature engineering."""
import json
import numpy as np
import pandas as pd
from .config import MEAL_SLOTS, WEATHER
from . import db as dbm

ALIASES = {  # accepted column names -> internal name (PDF schema first)
    "service_date": "service_date", "date": "service_date",
    "meal_slot": "meal_slot", "item": "item", "item_name": "item", "item_id": "item",
    "units_prepared": "units_prepared", "prepared": "units_prepared",
    "units_sold": "units_sold", "sold": "units_sold",
    "leftover_units": "leftover_units", "leftover": "leftover_units",
    "other_disposal": "other_disposal", "price_band": "price_band", "event_flag": "event_flag",
    "exam_flag": "exam_flag", "day_type": "day_type", "weather": "weather", "stockout_flag": "stockout_flag"}
REQUIRED = ["service_date", "meal_slot", "item", "units_prepared", "units_sold", "leftover_units"]


def price_band(p):
    return "Low" if p <= 15 else ("Mid" if p <= 30 else "High")


# ----------------------------------------------------------------------------- validation
def validate_records(df_raw, known_items):
    """Validate an uploaded/typed table.  Returns (clean_df, report).
    Rows with ERRORS are rejected; rows with WARNINGS are kept.  Raw data is never modified in place."""
    issues, df = [], df_raw.copy()
    df.columns = [ALIASES.get(str(c).strip().lower().replace(" ", "_"), str(c).strip().lower()) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return df.iloc[0:0], {"ok": False, "fatal": f"Missing required columns: {missing}", "issues": [],
                              "rows_total": len(df_raw), "rows_ok": 0, "rows_rejected": len(df_raw)}
    df["_row"] = np.arange(2, len(df) + 2)            # spreadsheet row number (header = row 1)
    bad = pd.Series(False, index=df.index)

    def flag(mask, level, msg):
        nonlocal bad
        for r in df.loc[mask, "_row"]:
            issues.append({"row": int(r), "level": level, "issue": msg})
        if level == "error":
            bad |= mask

    df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce")
    flag(df["service_date"].isna(), "error", "Invalid or missing date")
    df["meal_slot"] = df["meal_slot"].astype(str).str.strip().str.title()
    flag(~df["meal_slot"].isin(MEAL_SLOTS), "error", f"meal_slot must be one of {MEAL_SLOTS}")
    df["item"] = df["item"].astype(str).str.strip()
    known = {k.lower() for k in known_items}
    flag(~df["item"].str.lower().isin(known), "error", "Unknown food item (add it in Food Items first)")
    for c in ["units_prepared", "units_sold", "leftover_units"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        flag(df[c].isna(), "error", f"{c} missing / not a number")
        flag(df[c] < 0, "error", f"{c} is negative")
        flag((df[c] % 1 != 0) & df[c].notna(), "error", f"{c} must be a whole number")
    if "other_disposal" not in df.columns:
        df["other_disposal"] = 0
    df["other_disposal"] = pd.to_numeric(df["other_disposal"], errors="coerce").fillna(0)
    # FR-01 reconciliation: prepared = sold + leftover (+ documented other disposal)
    recon = df["units_prepared"] - df["units_sold"] - df["leftover_units"] - df["other_disposal"]
    flag(recon.abs() > 0, "error", "FR-01 reconciliation failed: prepared != sold + leftover + other_disposal")
    for c, default in [("event_flag", 0), ("exam_flag", 0), ("stockout_flag", None)]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            flag(~df[c].isin([0, 1]) & df[c].notna(), "error", f"{c} must be 0 or 1")
    if "weather" in df:
        df["weather"] = df["weather"].astype(str).str.strip().str.title().replace({"Nan": "Sunny", "": "Sunny"})
        flag(~df["weather"].isin(WEATHER), "error", f"weather must be one of {WEATHER}")
    dup_in_file = df.duplicated(["service_date", "meal_slot", "item"], keep="first") & ~bad
    flag(dup_in_file, "error", "Duplicate date/meal_slot/item inside the file")
    ok = df[~bad].copy()
    # outlier warnings (robust z-score per item) - kept, but flagged for the manager
    if len(ok) > 20:
        g = ok.groupby(["item", "meal_slot"])["units_sold"]
        med, mad = g.transform("median"), g.transform(lambda s: (s - s.median()).abs().median()) + 1e-9
        z = 0.6745 * (ok["units_sold"] - med) / mad
        for r in ok.loc[z.abs() > 6, "_row"]:
            issues.append({"row": int(r), "level": "warning", "issue": "Outlier: sales far from this item's usual level"})
    ok["service_date"] = ok["service_date"].dt.strftime("%Y-%m-%d")
    rep = {"ok": True, "rows_total": int(len(df_raw)), "rows_ok": int(len(ok)),
           "rows_rejected": int(bad.sum()), "issues": issues[:200], "issue_count": len(issues)}
    return ok.drop(columns=["_row"]), rep


def insert_records(conn, clean, origin="import"):
    """Insert validated rows. Existing (date, slot, item) rows are skipped, never overwritten."""
    items = {r["name"].lower(): r for r in dbm.rows(conn, "SELECT * FROM food_items")}
    cal = {r["service_date"]: r for r in dbm.rows(conn, "SELECT * FROM event_calendar")}
    added = skipped = 0
    for r in clean.itertuples(index=False):
        it = items[r.item.lower()]
        d = pd.Timestamp(r.service_date)
        c = cal.get(r.service_date, {})
        ev = int(getattr(r, "event_flag", np.nan) if pd.notna(getattr(r, "event_flag", np.nan)) else c.get("event_flag", 0))
        ex = int(getattr(r, "exam_flag", np.nan) if pd.notna(getattr(r, "exam_flag", np.nan)) else c.get("exam_flag", 0))
        so = getattr(r, "stockout_flag", np.nan)
        # when the stock-out flag is not supplied we assume 'sold out' means possible censoring
        so = int(so) if pd.notna(so) else int(r.leftover_units == 0 and r.units_sold > 0)
        wx = getattr(r, "weather", "Sunny")
        wx = wx if wx in WEATHER else "Sunny"
        cur = conn.execute("""INSERT OR IGNORE INTO demand_records(service_date,meal_slot,item_id,units_prepared,units_sold,
            leftover_units,other_disposal,price_band,event_flag,exam_flag,day_type,weather,stockout_flag,data_origin)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                           (r.service_date, r.meal_slot, it["id"], int(r.units_prepared), int(r.units_sold),
                            int(r.leftover_units), int(r.other_disposal), price_band(it["selling_price"]), ev, ex,
                            "Weekend" if d.dayofweek >= 5 else "Weekday", wx, so, origin))
        added += cur.rowcount
        skipped += 1 - cur.rowcount
    conn.commit()
    return added, skipped


def read_upload(file_storage_or_path, filename):
    name = filename.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file_storage_or_path)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_storage_or_path)
    raise ValueError("Only .csv, .xlsx and .xls files are supported")


# ----------------------------------------------------------------------------- history & censoring
def load_history(conn, include_synthetic=True):
    """Demand history as a DataFrame (closed days excluded, NFR-03)."""
    origin = "" if include_synthetic else "AND d.data_origin != 'synthetic'"
    df = pd.DataFrame(dbm.rows(conn, f"""
        SELECT d.id, d.service_date, d.meal_slot, f.name AS item, d.item_id, d.units_prepared AS prepared,
               d.units_sold AS sold, d.leftover_units AS leftover, d.other_disposal, d.event_flag, d.exam_flag,
               d.weather, d.day_type, d.stockout_flag, d.demand_estimate, d.true_demand_synthetic, d.data_origin
        FROM demand_records d JOIN food_items f ON f.id=d.item_id
        LEFT JOIN event_calendar c ON c.service_date=d.service_date
        WHERE COALESCE(c.closed,0)=0 {origin} ORDER BY d.service_date, f.name, d.meal_slot"""))
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["service_date"])
    df["censored"] = censored_mask(df)
    return df


def censored_mask(df):
    """FR-03: a record is treated as CENSORED when units sold out before the service ended.
    Sales then only show a LOWER BOUND of demand.  Rule: stockout_flag=1 OR (leftover==0 AND sold>0)."""
    return ((df["stockout_flag"] == 1) | ((df["leftover"] == 0) & (df["sold"] > 0))).astype(int)


def reconciliation_ledger(df):
    """CP-1 / FR-01: per-item reconciliation summary + list of censored days."""
    d = df.copy()
    d["gap"] = d["prepared"] - d["sold"] - d["leftover"] - d["other_disposal"]
    led = d.groupby("item").agg(records=("id", "count"), prepared=("prepared", "sum"), sold=("sold", "sum"),
                                leftover=("leftover", "sum"), other_disposal=("other_disposal", "sum"),
                                unreconciled=("gap", lambda s: int((s != 0).sum())),
                                censored_days=("censored", "sum")).reset_index()
    led["censored_pct"] = (100 * led["censored_days"] / led["records"]).round(1)
    led["reconciled"] = led["unreconciled"] == 0
    return led


# ----------------------------------------------------------------------------- features
NUM_FEATS = ["dow", "month", "dom", "is_weekend", "event_flag", "exam_flag",
             "lag1", "lag7", "lag14", "roll7", "roll28", "sn4", "item_hist_mean"]
CAT_FEATS = ["item", "meal_slot", "weather"]
FEATURES = NUM_FEATS + CAT_FEATS


def add_lag_features(g, ycol="y"):
    """g: ONE item+slot series on a contiguous daily DatetimeIndex; ycol is NaN where unknown/closed/future.
    Every lag/rolling value uses shift(>=1) so a row can only see PAST information (no leakage)."""
    s = g[ycol]
    g["lag1"], g["lag7"], g["lag14"] = s.shift(1), s.shift(7), s.shift(14)
    p = s.shift(1)
    g["roll7"] = p.rolling(7, min_periods=1).mean()
    g["roll28"] = p.rolling(28, min_periods=1).mean()
    g["sn4"] = pd.concat([s.shift(7), s.shift(14), s.shift(21), s.shift(28)], axis=1).mean(axis=1)  # seasonal-naive
    g["item_hist_mean"] = p.expanding(min_periods=1).mean()
    base = g["roll28"].fillna(g["item_hist_mean"])
    g["lag1"] = g["lag1"].fillna(g["roll7"]).fillna(base)
    g["lag7"] = g["lag7"].fillna(g["sn4"]).fillna(base)
    g["lag14"] = g["lag14"].fillna(g["sn4"]).fillna(base)
    g["sn4"] = g["sn4"].fillna(g["roll7"]).fillna(base)
    g["roll7"] = g["roll7"].fillna(base)
    return g


def calendar_features(g):
    idx = g.index
    g["dow"], g["month"], g["dom"] = idx.dayofweek, idx.month, idx.day
    g["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    return g


def build_features(df, ycol):
    """df: history rows (date, item, meal_slot, weather, event_flag, exam_flag, <ycol>).
    Returns one row per record with FEATURES + target 'y'."""
    out = []
    for (item, slot), g in df.groupby(["item", "meal_slot"]):
        full = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        s = g.set_index("date").reindex(full)
        s.index.name = "date"
        s["y"] = s[ycol]
        s = add_lag_features(s)
        s = calendar_features(s)
        s = s.loc[g["date"]]                          # keep only real service rows
        s["item"], s["meal_slot"] = item, slot
        out.append(s.reset_index())
    f = pd.concat(out, ignore_index=True)
    f = f.dropna(subset=["item_hist_mean"])          # first day of each series has no past -> dropped
    return f


def chronological_split(dates, train=0.70, val=0.15):
    """Split by calendar DATE (never by random rows) so the future never predicts the past."""
    u = np.array(sorted(pd.unique(dates)))
    a, b = int(len(u) * train), int(len(u) * (train + val))
    return u[a - 1], u[b - 1]      # last train date, last validation date
