"""Forecasting pipeline: censoring-aware training, chronological evaluation, model saving, prediction."""
import json
import datetime as dt
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from . import db as dbm
from .data_pipeline import (FEATURES, NUM_FEATS, CAT_FEATS, load_history, build_features, chronological_split,
                            add_lag_features, calendar_features)

SEED = 42
BASELINES = {"Seasonal-naive baseline (same weekday, last 4 weeks)": "sn4",
             "Rolling 7-day mean baseline": "roll7"}


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = y - p
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "WAPE": float(np.abs(e).sum() / max(y.sum(), 1e-9) * 100), "n": int(len(y))}


def make_pipeline(kind):
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATS),
                             ("num", "passthrough", NUM_FEATS)])
    if kind == "rf":
        est = RandomForestRegressor(n_estimators=200, max_depth=14, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
    else:
        est = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED)
    return Pipeline([("prep", pre), ("model", est)])


MODEL_SETTINGS = {"Random Forest Regressor": ("rf", "n_estimators=200,max_depth=14,min_samples_leaf=3,seed=42"),
                  "Gradient Boosting Regressor": ("gb", "n_estimators=300,learning_rate=0.05,max_depth=3,subsample=0.8,seed=42")}


def impute_censored(df, f0, train_end):
    """FR-03: where stock-outs hid true demand, estimate it (Tobit-style).
    1) fit a quick model on UNCENSORED TRAIN rows only; 2) for each censored row take the expected demand given
    demand >= units sold:  E[D | D>=s] = mu + sigma*phi(a)/(1-Phi(a)),  a=(s-mu)/sigma.  Sales are only a lower bound."""
    tr = f0[(f0["date"] <= train_end) & (f0["censored"] == 0)]
    m = make_pipeline("gb").fit(tr[FEATURES], tr["sold"])
    pred = np.clip(m.predict(f0[FEATURES]), 0, None)
    rel = float(np.std((tr["sold"] - m.predict(tr[FEATURES])) / np.maximum(m.predict(tr[FEATURES]), 1)))
    rel = max(rel, 0.08)
    mu, s = pred, f0["sold"].to_numpy(float)
    sigma = np.maximum(rel * mu, 1.0)
    a = (s - mu) / sigma
    tail = np.maximum(1 - norm.cdf(a), 1e-6)
    est = mu + sigma * norm.pdf(a) / tail
    est = np.where(f0["censored"] == 1, np.clip(np.maximum(est, s), s, f0["capacity_cap"].to_numpy(float)), s)
    return pd.Series(est, index=f0["id"].to_numpy()), rel


def train_and_evaluate(conn, model_dir, include_synthetic=None, log_note=""):
    """Full workflow. Called from the CLI (train_model.py) or the Settings -> Retrain button. NEVER on page refresh."""
    st = dbm.get_settings(conn)
    inc = bool(int(st["include_synthetic_in_training"])) if include_synthetic is None else include_synthetic
    df = load_history(conn, inc)
    if df.empty or df["date"].nunique() < int(st["min_training_days"]):
        raise ValueError(f"Need at least {st['min_training_days']} days of history to train "
                         f"(found {0 if df.empty else df['date'].nunique()}). Import data first.")
    caps = {r["name"]: r["capacity"] for r in dbm.rows(conn, "SELECT name,capacity FROM food_items")}
    df["capacity_cap"] = df["item"].map(caps) * 1.5
    # ---- chronological split by DATE (70/15/15)
    tr_end, va_end = chronological_split(df["date"])
    # ---- pass 0: censoring-aware demand estimate
    f0 = build_features(df, "sold")
    est, rel_sigma = impute_censored(df, f0, tr_end)
    df["demand_est"] = df["id"].map(est).fillna(df["sold"])
    f = build_features(df, "demand_est")
    f["target"] = f["demand_est"]
    train, val, test = f[f["date"] <= tr_end], f[(f["date"] > tr_end) & (f["date"] <= va_end)], f[f["date"] > va_end]
    for nm, p in (("train", train), ("validation", val), ("test", test)):
        if p.empty:
            raise ValueError(f"The {nm} split is empty - not enough history.")
    # ---- candidate models
    preds = {n: {"val": val[c].to_numpy(), "test": test[c].to_numpy()} for n, c in BASELINES.items()}
    fitted = {}
    for name, (kind, _) in MODEL_SETTINGS.items():
        m = make_pipeline(kind).fit(train[FEATURES], train["target"])
        preds[name] = {"val": m.predict(val[FEATURES])}
        fitted[name] = m
    unc_v, unc_t = val["censored"].to_numpy() == 0, test["censored"].to_numpy() == 0
    comp = {}
    for n in preds:
        comp[n] = {"validation": metrics(val["sold"][unc_v], np.asarray(preds[n]["val"])[unc_v])}
    best = min(comp, key=lambda n: comp[n]["validation"]["WAPE"])        # chosen on VALIDATION only
    # ---- test: ML models refit on train+val (never saw test); baselines need no fitting
    tv = pd.concat([train, val])
    for name, (kind, _) in MODEL_SETTINGS.items():
        m2 = make_pipeline(kind).fit(tv[FEATURES], tv["target"])
        preds[name]["test"] = m2.predict(test[FEATURES])
        fitted[name + "|tv"] = m2
    for n in preds:
        comp[n]["test"] = metrics(test["sold"][unc_t], np.asarray(preds[n]["test"])[unc_t])
    # ---- residual ratio samples per item (validation, out-of-sample) -> prediction intervals / optimiser
    pv = np.clip(np.asarray(preds[best]["val"]), 1, None)
    val = val.assign(pred=pv, ratio=val["target"].to_numpy() / pv)
    ratios = {it: np.clip(g["ratio"].to_numpy(), 0.3, 2.5) for it, g in val.groupby("item")}
    allr = np.clip(val["ratio"].to_numpy(), 0.3, 2.5)
    # ---- test predictions of the selected model (for policy simulation, charts, error analysis)
    pt = np.clip(np.asarray(preds[best]["test"]), 0, None)
    tp = test[["date", "item", "meal_slot", "sold", "censored", "target", "weather", "event_flag", "exam_flag", "is_weekend", "sn4"]].copy()
    tp["pred"] = pt
    for n in preds:
        tp["p_" + n[:4]] = np.asarray(preds[n]["test"])
    meta_df = df.set_index(["item", "meal_slot", "date"])
    prep7 = df.assign(date=df["date"] + pd.Timedelta(days=7)).set_index(["item", "meal_slot", "date"])["prepared"]
    tp["prepared_lag7"] = prep7.reindex(pd.MultiIndex.from_frame(tp[["item", "meal_slot", "date"]])).to_numpy()
    tp["prepared_lag7"] = tp["prepared_lag7"].fillna(tp["sn4"])
    tp["prepared_actual"] = meta_df["prepared"].reindex(pd.MultiIndex.from_frame(tp[["item", "meal_slot", "date"]])).to_numpy()
    tp["true_demand"] = meta_df["true_demand_synthetic"].reindex(pd.MultiIndex.from_frame(tp[["item", "meal_slot", "date"]])).to_numpy()
    lo_r, hi_r = np.quantile(allr, 0.1), np.quantile(allr, 0.9)
    # ---- error breakdown by subset (T5) + 3 worst examples
    u = tp[tp["censored"] == 0].copy()
    u["abs_err"] = (u["sold"] - u["pred"]).abs()

    def wape_by(col):
        return {str(k): round(float(g["abs_err"].sum() / max(g["sold"].sum(), 1) * 100), 2) for k, g in u.groupby(col)}
    breakdown = {"by_item": wape_by("item"), "by_meal_slot": wape_by("meal_slot"),
                 "by_weekend": wape_by("is_weekend"), "by_exam": wape_by("exam_flag"),
                 "by_event": wape_by("event_flag"), "by_weather": wape_by("weather")}
    worst = u.nlargest(3, "abs_err")[["date", "item", "meal_slot", "sold", "pred", "abs_err"]]
    worst_ex = [{"date": r.date.strftime("%Y-%m-%d"), "item": r.item, "slot": r.meal_slot, "actual": int(r.sold),
                 "predicted": round(float(r.pred), 1), "abs_error": round(float(r.abs_err), 1)} for r in worst.itertuples()]
    # ---- synthetic-only diagnostics against hidden truth (NOT available for genuine data)
    diag = {}
    if tp["true_demand"].notna().all() and len(tp):
        tpd = tp.assign(lo=tp["pred"] * lo_r, hi=tp["pred"] * hi_r)
        cens = tp["censored"] == 1
        diag = {"wape_vs_true_demand_all_rows": round(metrics(tp["true_demand"], tp["pred"])["WAPE"], 2),
                "interval_80pct_coverage_vs_true_demand": round(float(((tpd["true_demand"] >= tpd["lo"]) & (tpd["true_demand"] <= tpd["hi"])).mean() * 100), 1),
                "censored_rows_test": int(cens.sum()),
                "naive_sales_as_demand_MAE_on_censored": round(float((tp.loc[cens, "true_demand"] - tp.loc[cens, "sold"]).abs().mean()), 2) if cens.any() else None,
                "censoring_aware_estimate_MAE_on_censored": round(float((tp.loc[cens, "true_demand"] - tp.loc[cens, "target"]).abs().mean()), 2) if cens.any() else None,
                "note": "Computed only because the data are synthetic and the true demand is known."}
    # ---- feature importance (permutation, on test rows, model fit on train+val)
    imp = {}
    mfinal = fitted.get(best + "|tv")
    if mfinal is not None:
        samp = test.sample(min(1200, len(test)), random_state=SEED)
        r = permutation_importance(mfinal, samp[FEATURES], samp["target"], n_repeats=3, random_state=SEED,
                                   scoring="neg_mean_absolute_error")
        tot = max(r.importances_mean.clip(0).sum(), 1e-9)
        imp = {c: round(float(max(v, 0) / tot * 100), 2) for c, v in zip(FEATURES, r.importances_mean)}
    # ---- deploy: refit selected model on ALL data
    pipe = None
    if best in MODEL_SETTINGS:
        pipe = make_pipeline(MODEL_SETTINGS[best][0]).fit(f[FEATURES], f["target"])
    version = "v" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    periods = {"train": (train["date"].min(), train["date"].max()), "validation": (val["date"].min(), val["date"].max()),
               "test": (test["date"].min(), test["date"].max())}
    meta = {"model_version": version, "model_name": best, "trained_at": dt.datetime.now().isoformat(timespec="seconds"),
            "selected_on": "validation WAPE (lowest)", "features": FEATURES,
            "split": {k: [v[0].strftime("%Y-%m-%d"), v[1].strftime("%Y-%m-%d")] for k, v in periods.items()},
            "rows": {"train": len(train), "validation": len(val), "test": len(test)},
            "comparison": comp, "importance": imp, "breakdown": breakdown, "worst_examples": worst_ex,
            "interval": {"p10_ratio": float(lo_r), "p90_ratio": float(hi_r), "method": "empirical residual ratios on validation"},
            "synthetic_diagnostics": diag, "data_includes_synthetic": bool(inc),
            "origins": {k: int(v) for k, v in df["data_origin"].value_counts().items()},
            "censored_share_pct": round(float(df["censored"].mean() * 100), 1), "censoring_rel_sigma": round(rel_sigma, 3),
            "metric_scope": "MAE/RMSE/WAPE computed on UNCENSORED rows only (sales = true demand). Seed=42.",
            "settings": {n: s for n, (_, s) in MODEL_SETTINGS.items()},
            "series_test": _series(tp, preds_cols=[c for c in tp.columns if c.startswith("p_")] + ["pred"]),
            "note": "Trained on SYNTHETIC data" if inc and set(df["data_origin"]) == {"synthetic"} else "Contains genuine records"}
    bundle = {"pipeline": pipe, "model_name": best, "baseline_col": BASELINES.get(best), "features": FEATURES,
              "meta": meta, "ratios": ratios, "all_ratios": allr, "test_predictions": tp}
    model_dir = Path(model_dir)
    (model_dir / "archive").mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_dir / "canteeniq_model.joblib")
    joblib.dump(bundle, model_dir / "archive" / f"model_{version}.joblib")
    (model_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    with open(model_dir / "experiment_log.jsonl", "a") as fh:      # T4: logged experiment settings
        fh.write(json.dumps({"ts": meta["trained_at"], "version": version, "note": log_note, "seed": SEED,
                             "split": meta["split"], "settings": meta["settings"], "selected": best,
                             "validation": {n: comp[n]["validation"] for n in comp},
                             "test": {n: comp[n]["test"] for n in comp}}, default=str) + "\n")
    # ---- persist: censoring-aware estimates + evaluation rows
    conn.executemany("UPDATE demand_records SET demand_estimate=? WHERE id=?",
                     [(float(v), int(i)) for i, v in zip(df["id"], df["demand_est"])])
    for n in comp:
        for split in ("validation", "test"):
            m = comp[n][split]; per = periods["validation" if split == "validation" else "test"]
            conn.execute("""INSERT INTO model_evaluations(trained_at,model_version,model_name,split,mae,rmse,wape,n_rows,
                period_start,period_end,selected) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                         (meta["trained_at"], version, n, split, m["MAE"], m["RMSE"], m["WAPE"], m["n"],
                          per[0].strftime("%Y-%m-%d"), per[1].strftime("%Y-%m-%d"), int(n == best)))
    conn.commit()
    return meta


def _series(tp, preds_cols):
    d = tp.groupby("date").agg(actual=("target", "sum"), pred=("pred", "sum")).reset_index()
    return {"dates": d["date"].dt.strftime("%Y-%m-%d").tolist(), "actual": d["actual"].round(1).tolist(),
            "predicted": d["pred"].round(1).tolist()}


# ============================================================================== prediction
class Forecaster:
    """Loads the saved Joblib bundle and produces forecasts. Never retrains."""
    def __init__(self, model_dir):
        self.path = Path(model_dir) / "canteeniq_model.joblib"
        self.bundle = joblib.load(self.path) if self.path.exists() else None

    @property
    def ready(self):
        return self.bundle is not None

    @property
    def meta(self):
        return self.bundle["meta"] if self.bundle else None

    def _predict_frame(self, X):
        b = self.bundle
        if b["pipeline"] is None:
            return X[b["baseline_col"]].to_numpy(float)
        return np.clip(b["pipeline"].predict(X[b["features"]]), 0, None)

    def _series(self, conn, item, slot, before):
        h = pd.DataFrame(dbm.rows(conn, """SELECT d.service_date AS date, COALESCE(d.demand_estimate,d.units_sold) AS y
            FROM demand_records d JOIN food_items f ON f.id=d.item_id LEFT JOIN event_calendar c ON c.service_date=d.service_date
            WHERE f.name=? AND d.meal_slot=? AND d.service_date<? AND COALESCE(c.closed,0)=0 ORDER BY d.service_date""",
                                  (item, slot, before.strftime("%Y-%m-%d"))))
        if h.empty:
            raise ValueError(f"No history for {item} / {slot} before {before.date()}")
        h["date"] = pd.to_datetime(h["date"])
        return h.set_index("date")["y"]

    def _feature_row(self, series, target, item, slot, weather, event, exam):
        idx = pd.date_range(series.index.min(), target, freq="D")
        g = pd.DataFrame({"y": series.reindex(idx)}, index=idx)
        g = calendar_features(add_lag_features(g)).iloc[[-1]].copy()
        g["item"], g["meal_slot"], g["weather"] = item, slot, weather
        g["event_flag"], g["exam_flag"] = event, exam
        return g

    def predict(self, conn, item, date, slot, event=None, exam=None, weather=None, max_h=30):
        if not self.ready:
            raise RuntimeError("No trained model found. Run `python train_model.py` or use Settings -> Retrain.")
        target = pd.Timestamp(date)
        series = self._series(conn, item, slot, target)
        last = series.index.max()
        h = max(1, (target - last).days)
        if h > max_h:
            raise ValueError(f"Date is {h} days after the last record; the limit is {max_h} days. Add recent data first.")
        cal = {r["service_date"]: r for r in dbm.rows(conn, "SELECT * FROM event_calendar WHERE service_date>=?",
                                                       (last.strftime("%Y-%m-%d"),))}
        c = cal.get(target.strftime("%Y-%m-%d"), {})
        event = int(c.get("event_flag", 0)) if event is None else int(event)
        exam = int(c.get("exam_flag", 0)) if exam is None else int(exam)
        weather = weather or "Sunny"
        s = series.copy()
        for d in pd.date_range(last + pd.Timedelta(days=1), target - pd.Timedelta(days=1)):   # recursive fill
            cd = cal.get(d.strftime("%Y-%m-%d"), {})
            if cd.get("closed"):
                continue
            row = self._feature_row(s, d, item, slot, "Sunny", int(cd.get("event_flag", 0)), int(cd.get("exam_flag", 0)))
            s.loc[d] = float(self._predict_frame(row)[0])
        row = self._feature_row(s, target, item, slot, weather, event, exam)
        pred = float(self._predict_frame(row)[0])
        # what-if reasons (not causal proof): switch each active factor to its neutral value
        reasons = []
        for label, col, neutral in (("Planned event", "event_flag", 0), ("Exam period", "exam_flag", 0), ("Weather", "weather", "Sunny")):
            if row[col].iloc[0] != neutral:
                alt = row.copy(); alt[col] = neutral
                delta = pred - float(self._predict_frame(alt)[0])
                reasons.append({"factor": label, "value": str(row[col].iloc[0]), "effect_units": round(delta, 1)})
        w = 1 + 0.04 * (h - 1)
        lo_r, hi_r = self.bundle["meta"]["interval"]["p10_ratio"], self.bundle["meta"]["interval"]["p90_ratio"]
        ratios = self.bundle["ratios"].get(item, self.bundle["all_ratios"])
        lo_i, hi_i = np.quantile(ratios, 0.1), np.quantile(ratios, 0.9)
        return {"item": item, "date": target.strftime("%Y-%m-%d"), "meal_slot": slot, "predicted": round(pred, 1),
                "lower": round(max(0, pred * (1 + (lo_i - 1) * w)), 1), "upper": round(pred * (1 + (hi_i - 1) * w), 1),
                "horizon_days": h, "model_name": self.bundle["model_name"], "model_version": self.meta["model_version"],
                "event_flag": event, "exam_flag": exam, "weather": weather, "reasons": reasons,
                "features": {k: (v.item() if hasattr(v, "item") else v) for k, v in row[self.bundle["features"]].iloc[0].items()},
                "uncertainty_note": "80% interval from validation residuals" + (", widened by a heuristic for horizon > 1 day" if h > 1 else "")}

    def samples(self, item, pred, horizon=1):
        """Demand distribution samples around a prediction (for optimiser expected-cost maths)."""
        r = self.bundle["ratios"].get(item, self.bundle["all_ratios"])
        w = 1 + 0.04 * (max(1, horizon) - 1)
        return np.clip(pred * (1 + (r - 1) * w), 0, None)


def fill_estimates(conn, fc):
    """Give every record that has no demand_estimate yet one, WITHOUT retraining.
    Uncensored rows: estimate = sold.  Censored (sold-out) rows: Tobit-style expected demand given demand >= sold,
    using the saved model's forecast for that day (history before the day only).  Falls back to sold if no model."""
    todo = dbm.rows(conn, """SELECT d.id, d.service_date, d.meal_slot, d.units_sold, d.leftover_units, d.stockout_flag,
                             d.event_flag, d.exam_flag, d.weather, f.name, f.capacity
                             FROM demand_records d JOIN food_items f ON f.id=d.item_id
                             WHERE d.demand_estimate IS NULL ORDER BY d.service_date""")
    n = 0
    sigma_rel = fc.meta.get("censoring_rel_sigma", 0.1) if fc.ready else 0.1
    for r in todo:
        sold = float(r["units_sold"]); est = sold
        cens = r["stockout_flag"] == 1 or (r["leftover_units"] == 0 and sold > 0)
        if cens and fc.ready:
            try:
                mu = fc.predict(conn, r["name"], r["service_date"], r["meal_slot"], r["event_flag"], r["exam_flag"], r["weather"])["predicted"]
                sigma = max(sigma_rel * mu, 1.0); a = (sold - mu) / sigma
                est = mu + sigma * norm.pdf(a) / max(1 - norm.cdf(a), 1e-6)
                est = float(min(max(est, sold), r["capacity"] * 1.5))
            except Exception:
                est = sold
        conn.execute("UPDATE demand_records SET demand_estimate=? WHERE id=?", (est, r["id"])); n += 1
    conn.commit()
    return n
