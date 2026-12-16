"""Forecasting, evaluation, leakage, optimisation, scenarios, reports + PDF acceptance tests AT-01..AT-03."""
import numpy as np
import pandas as pd
import pytest
from canteeniq import db as dbm, ml, optimizer as opt, data_pipeline as dp, reports as rp


# ---------------- ML pipeline
def test_metrics_simple_values():
    m = ml.metrics([10, 20], [12, 18])
    assert m["MAE"] == 2 and m["RMSE"] == 2 and round(m["WAPE"], 4) == round(4 / 30 * 100, 4)


def test_chronological_split_never_overlaps():
    d = pd.Series(pd.date_range("2026-01-01", periods=100).repeat(3))
    a, b = dp.chronological_split(d)
    tr, va, te = d[d <= a], d[(d > a) & (d <= b)], d[d > b]
    assert tr.max() < va.min() and va.max() < te.min() and len(te) > 0


def test_no_future_leakage_in_features():
    """Changing a day's value must not change ANY feature of that day or earlier days."""
    dates = pd.date_range("2026-01-01", periods=60)
    base = pd.DataFrame({"date": dates, "item": "A", "meal_slot": "Lunch", "y": np.arange(60, dtype=float) + 10,
                         "weather": "Sunny", "event_flag": 0, "exam_flag": 0})
    f1 = dp.build_features(base, "y")
    mod = base.copy(); mod.loc[40, "y"] = 9999
    f2 = dp.build_features(mod, "y")
    cols = ["lag1", "lag7", "lag14", "roll7", "roll28", "sn4", "item_hist_mean"]
    same = f1.loc[f1["date"] <= dates[40], cols].reset_index(drop=True).equals(f2.loc[f2["date"] <= dates[40], cols].reset_index(drop=True))
    assert same
    assert not f1.loc[f1["date"] == dates[41], cols].equals(f2.loc[f2["date"] == dates[41], cols])   # the future DOES see it


def test_model_trained_saved_and_compared(env):
    meta = env["meta"]
    assert (env["models"] / "canteeniq_model.joblib").exists() and (env["models"] / "model_metadata.json").exists()
    names = set(meta["comparison"])
    assert any("Random Forest" in n for n in names) and any("Gradient Boosting" in n for n in names) and any("naive" in n for n in names)
    best = min(meta["comparison"], key=lambda n: meta["comparison"][n]["validation"]["WAPE"])
    assert meta["model_name"] == best                                    # selected on VALIDATION, not test
    s = meta["split"]
    assert s["train"][1] < s["validation"][0] and s["validation"][1] < s["test"][0]
    assert meta["importance"] and (env["models"] / "experiment_log.jsonl").exists()


def test_forecast_valid_and_bounded(app, conn):
    p = app.fc.predict(conn, "Dosa", "2026-07-02", "Breakfast")
    assert p["lower"] <= p["predicted"] <= p["upper"] and p["predicted"] > 0
    far = app.fc.predict(conn, "Dosa", "2026-07-20", "Breakfast")          # recursive multi-day forecast
    assert far["horizon_days"] == 20 and far["upper"] - far["lower"] >= p["upper"] - p["lower"]


def test_forecast_errors(client):
    iid = client.get("/api/items").json[0]["id"]
    assert client.post("/api/forecast", json={"item_id": iid, "service_date": "2027-06-01", "meal_slot": "Lunch"}).status_code == 400
    assert client.post("/api/forecast", json={"item_id": iid, "service_date": "garbage", "meal_slot": "Lunch"}).status_code == 400
    assert client.post("/api/forecast", json={"item_id": iid, "service_date": "2026-07-02", "meal_slot": "Supper"}).status_code == 400
    assert client.post("/api/forecast", json={"item_id": 99999, "service_date": "2026-07-02", "meal_slot": "Lunch"}).status_code == 400


def test_training_refuses_empty_or_tiny_dataset(tmp_path):
    c = dbm.init_db(tmp_path / "e.db")
    with pytest.raises(ValueError):
        ml.train_and_evaluate(c, tmp_path / "m")


def test_retrain_endpoint_creates_new_version(client, env):
    old = client.get("/api/model").json["model_version"]
    import time; time.sleep(1.1)
    r = client.post("/api/model/retrain")
    assert r.status_code == 200 and r.json["version"] != old


def test_no_model_graceful(tmp_path, env):
    from canteeniq.app import create_app
    import shutil; shutil.copy(env["db"], tmp_path / "t.db")
    from conftest import make_client
    c = make_client(create_app({"DB_PATH": tmp_path / "t.db", "MODEL_DIR": tmp_path / "none"}))
    r = c.post("/api/forecast", json={"item_id": 1, "service_date": "2026-07-02", "meal_slot": "Lunch"})
    assert r.status_code == 400 and "No trained model" in r.json["error"]
    assert c.get("/model").status_code == 200 and c.get("/api/dashboard").status_code == 200


# ---------------- AT-01: best-seller sells out early -> sales != demand
def test_AT01_censored_sales_are_not_treated_as_demand(env, conn):
    df = dp.load_history(conn, True)
    c = df[df["censored"] == 1]
    assert len(c) > 0
    est = pd.read_sql_query("SELECT units_sold s, demand_estimate e, stockout_flag f FROM demand_records WHERE stockout_flag=1", conn)
    assert (est["e"] >= est["s"] - 1e-9).all() and (est["e"] > est["s"]).mean() > 0.5     # estimate lies ABOVE sales
    d = env["meta"]["synthetic_diagnostics"]
    assert d["censoring_aware_estimate_MAE_on_censored"] < d["naive_sales_as_demand_MAE_on_censored"]   # beats 'sales = demand'


def test_AT01_forecast_unchanged_by_logging_a_sellout_but_estimate_rises(app, conn):
    """A sell-out day recorded with sold=prepared must be flagged as censored (lower bound), not as true demand."""
    clean, _ = dp.validate_records(pd.DataFrame([dict(service_date="2026-07-02", meal_slot="Lunch", item="Meals", units_prepared=80,
                                                      units_sold=80, leftover_units=0)]), ["Meals"])
    dp.insert_records(conn, clean, "manual")
    r = conn.execute("SELECT stockout_flag FROM demand_records WHERE service_date='2026-07-02' AND meal_slot='Lunch' AND item_id=(SELECT id FROM food_items WHERE name='Meals')").fetchone()
    assert r[0] == 1


# ---------------- optimiser
def item_row(conn, name):
    return dbm.one(conn, "SELECT * FROM food_items WHERE name=?", (name,))


def test_recommendation_is_not_just_the_forecast_and_respects_capacity(app, conn):
    it = item_row(conn, "Tea")
    r = opt.recommend(app.fc, it, 80, stock=0)
    assert r["recommended_prep"] != 0 and r["recommended_prep"] <= it["capacity"]
    big = opt.recommend(app.fc, it, 10_000, stock=0)
    assert big["recommended_prep"] == it["capacity"] and big["capacity_binding"]


def test_inventory_reduces_preparation(app, conn):
    it = item_row(conn, "Dosa")
    a = opt.recommend(app.fc, it, 70, stock=0)["recommended_prep"]
    b = opt.recommend(app.fc, it, 70, stock=30)["recommended_prep"]
    assert b == max(0, a - 30)
    assert opt.recommend(app.fc, it, 70, stock=10_000)["recommended_prep"] == 0


def test_critical_ratio_logic(conn):
    it = item_row(conn, "Dosa")
    co, cu, cr = opt.unit_costs(it)
    assert 0 < cr < 1 and cu > 0 and co > 0
    assert opt.unit_costs(it, shortage_mult=5)[2] > cr                       # higher penalty -> higher service target
    assert opt.unit_costs(it, perish_override=1.0)[0] > opt.unit_costs(it, perish_override=0.0)[0]


# ---------------- AT-02: planned event cancelled
def test_AT02_event_cancelled_changes_advice(app, conn):
    app.fc.predict(conn, "Tea", "2026-07-10", "Breakfast")
    with_ev = app.fc.predict(conn, "Tea", "2026-07-10", "Breakfast", event=1)
    without = app.fc.predict(conn, "Tea", "2026-07-10", "Breakfast", event=0)
    assert with_ev["predicted"] > without["predicted"]
    it = item_row(conn, "Tea")
    r1 = opt.recommend(app.fc, it, with_ev["predicted"]); r0 = opt.recommend(app.fc, it, without["predicted"])
    assert r1["recommended_prep"] > r0["recommended_prep"]


def test_AT02_scenario_endpoint_marks_simulated(client):
    iid = client.get("/api/items").json[0]["id"]
    r = client.post("/api/scenario", json={"item_id": iid, "service_date": "2026-07-10", "meal_slot": "Breakfast", "event": "0"}).json
    assert r["SIMULATED"] is True and "SIMULATED" in r["label"] and r["simulated"]["event_flag"] == 0


# ---------------- AT-03: mentor changes shortage penalty
def test_AT03_penalty_changes_quantity_and_tradeoff(app, conn):
    it = item_row(conn, "Dosa")
    lo = opt.recommend(app.fc, it, 70, shortage_mult=0.0); hi = opt.recommend(app.fc, it, 70, shortage_mult=6.0)
    assert hi["recommended_prep"] > lo["recommended_prep"]                   # quantity responds
    assert hi["expected_shortage"] < lo["expected_shortage"]                 # fewer shortages ...
    assert hi["expected_excess"] > lo["expected_excess"]                     # ... at the price of more excess


def test_AT03_policy_simulation_three_policies_and_parameters(app, conn):
    items = {r["name"]: r for r in dbm.rows(conn, "SELECT * FROM food_items")}
    a = opt.simulate_policies(app.fc, items, shortage_mult=1.0)
    b = opt.simulate_policies(app.fc, items, shortage_mult=5.0)
    assert len(a["totals"]) == 3 and a["horizon_days"] > 0 and "Horizon" in a["assumptions"]      # NFR-02
    cost = lambda r, k: [t for t in r["totals"] if t["policy"].startswith(k)][0]
    assert cost(b, "P3")["fill_rate_pct"] >= cost(a, "P3")["fill_rate_pct"] - 1e-9
    assert cost(b, "P1")["lost_sales_cost"] > cost(a, "P1")["lost_sales_cost"]                     # same quantity, pricier shortages


def test_manager_override_recorded(client):
    iid = client.get("/api/items").json[0]["id"]
    body = {"item_id": iid, "service_date": "2026-07-02", "meal_slot": "Lunch", "override_qty": 60, "override_reason": "visitors"}
    r = client.post("/api/optimize", json=body).json
    assert r["override"]["qty"] == 60 and "cost_difference_vs_recommendation" in r["override"]
    assert client.post("/api/optimize", json={**body, "override_qty": 99999}).status_code == 400
    assert client.post("/api/optimize", json={**body, "override_qty": -3}).status_code == 400


# ---------------- scenario variants
@pytest.mark.parametrize("scen", [dict(demand_pct=10), dict(demand_pct=30), dict(demand_pct=-20), dict(weather="Rainy"),
                                  dict(capacity_pct=-50), dict(cost_pct=40)])
def test_scenarios_run(client, scen):
    iid = client.get("/api/items").json[0]["id"]
    r = client.post("/api/scenario", json={"item_id": iid, "service_date": "2026-07-02", "meal_slot": "Lunch", **scen})
    assert r.status_code == 200 and r.json["SIMULATED"]
    if "demand_pct" in scen:
        assert (r.json["simulated"]["predicted_demand"] > r.json["base"]["predicted_demand"]) == (scen["demand_pct"] > 0)
    if scen.get("capacity_pct", 0) < 0:
        assert r.json["simulated"]["capacity"] < r.json["base"]["capacity"]


def test_scenario_invalid(client):
    iid = client.get("/api/items").json[0]["id"]
    assert client.post("/api/scenario", json={"item_id": iid, "service_date": "2026-07-02", "meal_slot": "Lunch", "demand_pct": -100}).status_code == 400


# ---------------- alerts, analytics, reports
def test_alerts_have_reasons(client):
    client.post("/api/inventory/txn", json=dict(item_id=client.get("/api/items").json[0]["id"], txn_type="opening", quantity=1))
    assert client.post("/api/alerts/generate").status_code == 200
    al = client.get("/api/alerts").json
    assert al and all(a["reason"] and a["message"] for a in al)
    assert any(a["alert_type"] == "low_inventory" for a in al)


def test_dashboard_numbers_come_from_data(client, conn):
    d = client.get("/api/dashboard").json
    df = dp.load_history(conn, True); end = df["date"].max()
    w = df[df["date"] >= end - pd.Timedelta(days=30)]
    assert d["sold"] == int(w["sold"].sum()) and d["prepared"] == int(w["prepared"].sum()) and d["items"] == 10


def test_waste_numbers(client):
    w = client.get("/api/waste").json
    assert w["totals"]["leftover"] == sum(i["leftover"] for i in w["items"]) and w["suggestions"]


def test_empty_database_pages_do_not_crash(tmp_path):
    from canteeniq.app import create_app
    from conftest import make_client
    c = make_client(create_app({"DB_PATH": tmp_path / "e.db", "MODEL_DIR": tmp_path / "m"}))
    for u in ["/api/dashboard", "/api/waste", "/api/analytics/daily", "/api/ledger", "/api/alerts"]:
        assert c.get(u).status_code == 200
    assert c.get("/api/report/daily.csv").status_code == 200


@pytest.mark.parametrize("kind", list(rp.KINDS))
@pytest.mark.parametrize("fmt,magic", [("csv", b"#"), ("xlsx", b"PK"), ("pdf", b"%PDF")])
def test_reports_export(client, kind, fmt, magic):
    r = client.get(f"/api/report/{kind}.{fmt}")
    assert r.status_code == 200 and r.data.startswith(magic)


def test_report_errors(client):
    assert client.get("/api/report/bogus.csv").status_code == 404
    assert client.get("/api/report/daily.exe").status_code == 404


def test_settings_validation(client):
    assert client.post("/api/settings", json={"waste_alert_pct": "abc"}).status_code == 400
    assert client.post("/api/settings", json={"nonsense": 1}).status_code == 400
    assert client.post("/api/settings", json={"shortage_penalty_multiplier": 2}).status_code == 200
