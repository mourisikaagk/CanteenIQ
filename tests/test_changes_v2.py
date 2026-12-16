"""Tests for the v2 changes: consistent waste cost, history page, resolvable alerts, stock deduction,
instant demand estimates for new rows, inventory error codes, help text, synthetic tag."""
import pytest
import pandas as pd
from canteeniq import db as dbm, optimizer as opt, analytics as an


def first_item(client):
    return client.get("/api/items").json[0]


# ---- 1. waste cost uses the optimiser's Co
def test_waste_cost_matches_optimizer_cost(client, conn):
    w = client.get("/api/waste").json
    it = dbm.one(conn, "SELECT * FROM food_items WHERE name=?", (w["items"][0]["item"],))
    co = opt.unit_costs(it)[0]
    assert w["items"][0]["waste_cost"] == pytest.approx(w["items"][0]["leftover"] * co, rel=1e-3)
    assert "same" in w["cost_note"].lower() and "optimizer" in w["cost_note"].lower()
    assert client.get("/api/dashboard").json["waste_cost"] > 0


# ---- 3. history
def test_recommendation_history_and_overrides(client):
    iid = first_item(client)["id"]
    base = {"item_id": iid, "service_date": "2026-07-02", "meal_slot": "Lunch"}
    client.post("/api/optimize", json=base)
    client.post("/api/optimize", json={**base, "override_qty": 40, "override_reason": "visitors"})
    allr = client.get("/api/recommendations").json
    ov = client.get("/api/recommendations?overrides=1").json
    assert len(allr) == 2 and len(ov) == 1 and ov[0]["override_reason"] == "visitors" and ov[0]["override_qty"] == 40
    csv = client.get("/api/recommendations?format=csv")
    assert csv.status_code == 200 and b"override_qty" in csv.data
    assert client.get("/history").status_code == 200


# ---- 4. resolve alerts
def test_resolve_alert_stays_resolved(client):
    iid = first_item(client)["id"]
    client.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="opening", quantity=1))
    client.post("/api/alerts/generate")
    al = [a for a in client.get("/api/alerts").json if a["alert_type"] == "low_inventory"]
    assert al
    assert client.post(f"/api/alerts/{al[0]['id']}/resolve").status_code == 200
    assert al[0]["id"] not in [a["id"] for a in client.get("/api/alerts").json]
    client.post("/api/alerts/generate")                                       # refresh must not bring it back
    assert not [a for a in client.get("/api/alerts").json if a["alert_type"] == "low_inventory" and a["item_id"] == al[0]["item_id"]]
    assert client.post("/api/alerts/99999/resolve").status_code == 404


# ---- 5. optional stock deduction
REC = dict(service_date="2026-07-02", meal_slot="Lunch", units_prepared=50, units_sold=40, leftover_units=10)


def stock(client, iid):
    return [i for i in client.get("/api/inventory").json if i["item_id"] == iid][0]["current_stock"]


def test_deduction_is_optional_and_partial(client):
    it = first_item(client); iid = it["id"]
    client.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="opening", quantity=100))
    assert client.post("/api/demand", json={**REC, "item_id": iid}).status_code == 201
    assert stock(client, iid) == 100                                            # unchecked: no change
    r = client.post("/api/demand", json={**REC, "item_id": iid, "service_date": "2026-07-03", "deduct_stock": 1}).json
    assert r["deducted"] == 40 and stock(client, iid) == 60
    client.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="reconciliation", quantity=10))
    r = client.post("/api/demand", json={**REC, "item_id": iid, "service_date": "2026-07-04", "deduct_stock": 1}).json
    assert r["deducted"] == 10 and "warning" in r and stock(client, iid) == 0   # only what was available


# ---- 6. immediate estimate for new rows
def test_new_sold_out_row_gets_estimate_without_retrain(client, conn):
    iid = [i for i in client.get("/api/items").json if i["name"] == "Meals"][0]["id"]
    r = client.post("/api/demand", json=dict(item_id=iid, service_date="2026-07-02", meal_slot="Lunch",
                                             units_prepared=80, units_sold=80, leftover_units=0))
    assert r.status_code == 201
    row = dbm.one(dbm.connect(client.application.config["DB_PATH"]),
                  "SELECT units_sold s, demand_estimate e, stockout_flag f FROM demand_records WHERE item_id=? AND service_date='2026-07-02' AND meal_slot='Lunch'", (iid,))
    assert row["f"] == 1 and row["e"] is not None and row["e"] >= row["s"]
    # an ordinary row: estimate equals sales
    r = client.post("/api/demand", json=dict(item_id=iid, service_date="2026-07-03", meal_slot="Lunch",
                                             units_prepared=100, units_sold=70, leftover_units=30))
    row = dbm.one(dbm.connect(client.application.config["DB_PATH"]),
                  "SELECT units_sold s, demand_estimate e FROM demand_records WHERE item_id=? AND service_date='2026-07-03' AND meal_slot='Lunch'", (iid,))
    assert row["e"] == row["s"]


# ---- 7. inventory error codes
@pytest.mark.parametrize("body,status,code", [
    (dict(txn_type="consumed", quantity=1e9), 409, "insufficient_stock"),
    (dict(txn_type="received", quantity=-1), 400, "invalid_quantity"),
    (dict(txn_type="received", quantity="abc"), 400, "invalid_quantity"),
    (dict(txn_type="received", quantity=0), 400, "invalid_quantity"),
    (dict(txn_type="adjustment", quantity=-1e9), 400, "negative_stock"),
    (dict(txn_type="bogus", quantity=5), 400, "unknown_type"),
    (dict(txn_type="opening", quantity=-5), 400, "invalid_quantity"),
])
def test_inventory_error_codes(client, body, status, code):
    iid = first_item(client)["id"]
    r = client.post("/api/inventory/txn", json={"item_id": iid, **body})
    assert r.status_code == status and r.json["code"] == code


def test_inventory_unknown_item_and_reconcile_errors(client):
    r = client.post("/api/inventory/txn", json=dict(item_id=99999, txn_type="received", quantity=5))
    assert r.status_code == 404 and r.json["code"] == "item_not_found"
    r = client.post("/api/inventory/reconcile", json=dict(item_id=1))
    assert r.status_code == 400 and r.json["code"] == "invalid_input"


# ---- UI-level: help text, tag, no banner, dead link gone
def test_help_text_on_every_page_and_no_yellow_banner(client):
    for p in ["/", "/items", "/inventory", "/demand", "/forecast", "/analytics", "/waste", "/optimizer", "/history",
              "/scenario", "/insights", "/model", "/reports", "/settings", "/users"]:
        html = client.get(p).data.decode()
        assert "How to use this page" in html and 'id="banner"' not in html and 'id="synthtag"' in html


def test_dead_link_removed_and_model_page_keeps_synthetic_notice(client):
    assert "github.com" not in client.get("/demand").data.decode()
    assert "mnote" in client.get("/model").data.decode()
