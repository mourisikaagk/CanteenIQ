"""Database, validation, items, inventory, demand recording, routes."""
import io
import pandas as pd
import pytest
from canteeniq import db as dbm, data_pipeline as dp


# ---------------- database
def test_schema_and_constraints(conn):
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with pytest.raises(Exception):
        conn.execute("INSERT INTO food_items(name,selling_price,prep_cost,capacity,perishability) VALUES('Bad',-1,1,10,0.1)")
    with pytest.raises(Exception):
        conn.execute("INSERT INTO demand_records(service_date,meal_slot,item_id,units_prepared,units_sold,leftover_units,day_type,data_origin) VALUES('2026-01-01','Lunch',9999,1,1,0,'Weekday','manual')")
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"food_items", "inventory", "inventory_transactions", "demand_records", "forecasts", "recommendations", "alerts", "scenario_results", "model_evaluations", "event_calendar"} <= tables


def test_synthetic_rows_are_labelled(conn):
    origins = {r[0] for r in conn.execute("SELECT DISTINCT data_origin FROM demand_records")}
    assert origins == {"synthetic"}


# ---------------- data validation
def mk(**kw):
    base = dict(service_date="2026-07-02", meal_slot="Lunch", item="Dosa", units_prepared=50, units_sold=40, leftover_units=10)
    base.update(kw); return pd.DataFrame([base])


def test_fr01_reconciliation_rejects_mismatch():
    clean, rep = dp.validate_records(mk(units_sold=45), ["Dosa"])
    assert clean.empty and any("FR-01" in i["issue"] for i in rep["issues"])


def test_fr01_other_disposal_is_allowed():
    clean, rep = dp.validate_records(mk(units_sold=40, leftover_units=5, other_disposal=5), ["Dosa"])
    assert len(clean) == 1


@pytest.mark.parametrize("bad", [dict(units_sold=-1, units_prepared=9, leftover_units=10), dict(meal_slot="Dinner"),
                                 dict(item="Nope"), dict(service_date="not a date"), dict(units_prepared=None)])
def test_invalid_rows_rejected(bad):
    clean, rep = dp.validate_records(mk(**bad), ["Dosa"])
    assert clean.empty and rep["rows_rejected"] == 1


def test_missing_columns_and_empty_dataset():
    clean, rep = dp.validate_records(pd.DataFrame({"a": [1]}), ["Dosa"])
    assert not rep["ok"] and "Missing" in rep["fatal"]
    clean, rep = dp.validate_records(mk().iloc[0:0], ["Dosa"])
    assert rep["rows_total"] == 0


def test_duplicates_inside_file_detected():
    df = pd.concat([mk(), mk()])
    clean, rep = dp.validate_records(df, ["Dosa"])
    assert len(clean) == 1 and any("Duplicate" in i["issue"] for i in rep["issues"])


def test_censoring_rule():
    df = pd.DataFrame({"stockout_flag": [1, 0, 0], "leftover": [3, 0, 4], "sold": [10, 10, 10]})
    assert dp.censored_mask(df).tolist() == [1, 1, 0]


# ---------------- food items
ITEM = dict(name="Test Vada", selling_price=10, prep_cost=4, capacity=100, perishability=0.2, shelf_life_hours=6, shortage_penalty=2)


def test_item_crud(client):
    r = client.post("/api/items", json=ITEM); assert r.status_code == 201
    iid = r.json["id"]
    assert client.post("/api/items", json=ITEM).status_code == 400             # duplicate name
    assert client.put(f"/api/items/{iid}", json={**ITEM, "selling_price": 12}).status_code == 200
    assert [i for i in client.get("/api/items").json if i["id"] == iid][0]["selling_price"] == 12
    assert client.delete(f"/api/items/{iid}").status_code == 200


@pytest.mark.parametrize("patch", [dict(selling_price=0), dict(capacity=-5), dict(perishability=1.5), dict(name=""),
                                   dict(prep_cost=50), dict(selling_price="abc")])
def test_item_validation(client, patch):
    assert client.post("/api/items", json={**ITEM, **patch}).status_code == 400


def test_delete_item_with_records_needs_confirmation(client):
    iid = client.get("/api/items").json[0]["id"]
    assert client.delete(f"/api/items/{iid}").status_code == 409


def test_item_history(client):
    iid = client.get("/api/items").json[0]["id"]
    assert len(client.get(f"/api/items/{iid}/history").json) > 50


# ---------------- inventory
def test_inventory_flow_and_insufficient_stock(client):
    iid = client.get("/api/items").json[0]["id"]
    assert client.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="opening", quantity=50)).json["balance"] == 50
    assert client.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="received", quantity=30)).json["balance"] == 80
    assert client.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="consumed", quantity=20)).json["balance"] == 60
    r = client.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="consumed", quantity=999))
    assert r.status_code == 409 and r.json["code"] == "insufficient_stock" and "Insufficient" in r.json["error"]
    assert client.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="received", quantity=-5)).status_code == 400
    assert client.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="received", quantity="x")).status_code == 400
    rec = client.post("/api/inventory/reconcile", json=dict(item_id=iid, physical_count=55)).json
    assert rec["variance"] == -5
    assert client.get("/api/inventory/history").json[0]["txn_type"] == "reconciliation"
    assert client.post("/api/inventory/reconcile", json=dict(item_id=iid, physical_count=-1)).status_code == 400


# ---------------- demand recording & import
REC = dict(service_date="2026-07-02", meal_slot="Lunch", units_prepared=50, units_sold=40, leftover_units=10)


def test_record_demand_and_duplicate(client):
    iid = client.get("/api/items").json[0]["id"]
    assert client.post("/api/demand", json={**REC, "item_id": iid}).status_code == 201
    assert client.post("/api/demand", json={**REC, "item_id": iid}).status_code == 409
    assert client.post("/api/demand", json={**REC, "item_id": iid, "service_date": "2026-07-03", "units_sold": 99}).status_code == 400


def test_closed_day_blocks_recording_until_corrected(client):
    iid = client.get("/api/items").json[0]["id"]
    client.post("/api/calendar", json=dict(service_date="2026-07-05", closed=1, note="power cut"))
    assert client.post("/api/demand", json={**REC, "item_id": iid, "service_date": "2026-07-05"}).status_code == 400
    client.post("/api/calendar", json=dict(service_date="2026-07-05", closed=0, note="corrected"))   # NFR-03
    assert client.post("/api/demand", json={**REC, "item_id": iid, "service_date": "2026-07-05"}).status_code == 201


def test_import_csv_validate_only_and_real(client):
    csv = "date,item,meal_slot,prepared,sold,leftover\n2026-07-10,Dosa,Lunch,50,40,10\n2026-07-10,Dosa,Lunch,50,40,10\n2026-07-11,Dosa,Lunch,50,60,0\n"
    f = lambda: {"file": (io.BytesIO(csv.encode()), "x.csv"), "validate_only": "1"}
    r = client.post("/api/demand/import", data=f(), content_type="multipart/form-data").json
    assert r["rows_ok"] == 1 and r["rows_rejected"] == 2 and r["rows_imported"] == 0 and r["dry_run"]
    r = client.post("/api/demand/import", data={"file": (io.BytesIO(csv.encode()), "x.csv"), "origin": "observed"}, content_type="multipart/form-data").json
    assert r["rows_imported"] == 1
    origins = {o["data_origin"] for o in client.get("/api/settings").json["data_origins"]}
    assert "observed" in origins and "synthetic" in origins     # genuine data kept separate from synthetic


def test_import_errors(client):
    assert client.post("/api/demand/import", data={}, content_type="multipart/form-data").status_code == 400
    r = client.post("/api/demand/import", data={"file": (io.BytesIO(b"a,b\n1,2\n"), "x.csv")}, content_type="multipart/form-data")
    assert r.status_code == 400 and "Missing" in r.json["error"]
    r = client.post("/api/demand/import", data={"file": (io.BytesIO(b"x"), "x.txt")}, content_type="multipart/form-data")
    assert r.status_code == 400


# ---------------- routes
@pytest.mark.parametrize("p", ["/", "/items", "/inventory", "/demand", "/forecast", "/analytics", "/waste", "/optimizer",
                               "/scenario", "/insights", "/model", "/reports", "/settings"])
def test_every_page_loads(client, p):
    assert client.get(p).status_code == 200


def test_unknown_routes(client):
    assert client.get("/nope").status_code == 404
    assert client.get("/api/nope").status_code == 404
    assert client.get("/api/analytics/bogus").status_code == 404
