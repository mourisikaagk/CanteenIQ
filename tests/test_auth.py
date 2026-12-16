"""Login, roles, lockout, CSRF, first-run setup, user management, environment bootstrap."""
import shutil
import pytest
from canteeniq import db as dbm
from canteeniq.app import create_app
from conftest import make_client, PW


def raw_client(app):
    return app.test_client()


def login(cl, username, password):
    cl.get("/login")
    with cl.session_transaction() as s:
        tok = s["csrf"]
    return cl.post("/login", data={"username": username, "password": password, "csrf_token": tok})


@pytest.fixture()
def fresh(tmp_path, env):
    """App with an empty users table."""
    shutil.copy(env["db"], tmp_path / "t.db")
    return create_app({"DB_PATH": tmp_path / "t.db", "MODEL_DIR": env["models"], "TESTING": True})


# ---------------- access control
def test_pages_and_api_require_login(app):
    dbm.create_user(dbm.connect(app.config["DB_PATH"]), "boss", PW, "manager")
    cl = raw_client(app)
    for p in ["/", "/items", "/forecast", "/model", "/users"]:
        r = cl.get(p); assert r.status_code == 302 and "/login" in r.headers["Location"]
    for u in ["/api/items", "/api/dashboard", "/api/settings", "/api/report/daily.csv"]:
        assert cl.get(u).status_code == 401
    assert cl.get("/login").status_code == 200 and cl.get("/static/app.js").status_code == 200


def test_login_success_logout_and_generic_error(app):
    dbm.create_user(dbm.connect(app.config["DB_PATH"]), "boss", PW, "manager")
    cl = raw_client(app)
    bad = login(cl, "boss", "wrong-password")
    assert bad.status_code == 200 and b"Invalid username or password" in bad.data
    bad2 = login(cl, "nobody", "whatever12")
    assert b"Invalid username or password" in bad2.data                      # same message: no user enumeration
    assert login(cl, "boss", PW).status_code == 302
    assert cl.get("/api/me").json["username"] == "boss"
    with cl.session_transaction() as s:
        tok = s["csrf"]
    assert cl.post("/logout", data={"csrf_token": tok}).status_code == 302
    assert cl.get("/api/me").status_code == 401


def test_lockout_after_repeated_failures(app):
    dbm.create_user(dbm.connect(app.config["DB_PATH"]), "boss", PW, "manager")
    cl = raw_client(app)
    for _ in range(5):
        login(cl, "boss", "badbadbad1")
    r = login(cl, "boss", PW)                                                 # correct password, but locked
    assert b"Too many failed attempts" in r.data and r.status_code == 200
    c = dbm.connect(app.config["DB_PATH"]); c.execute("UPDATE users SET locked_until=0"); c.commit()
    assert login(cl, "boss", PW).status_code == 302


def test_open_redirect_is_blocked(app):
    dbm.create_user(dbm.connect(app.config["DB_PATH"]), "boss", PW, "manager")
    cl = raw_client(app); cl.get("/login")
    with cl.session_transaction() as s:
        tok = s["csrf"]
    r = cl.post("/login?next=//evil.com", data={"username": "boss", "password": PW, "csrf_token": tok})
    assert r.status_code == 302 and r.headers["Location"].endswith("/") and "evil.com" not in r.headers["Location"]


def test_csrf_required(app):
    cl = make_client(app)
    cl.environ_base.pop("HTTP_X_CSRF_TOKEN")
    assert cl.post("/api/settings", json={"waste_alert_pct": 10}).status_code == 403
    assert cl.post("/api/settings", json={"waste_alert_pct": 10}, headers={"X-CSRF-Token": "wrong"}).status_code == 403
    assert cl.post("/login", data={"username": "a", "password": "b"}).status_code == 403


def test_security_headers_and_passwords_hashed(app):
    cl = make_client(app)
    r = cl.get("/api/items")
    assert r.headers["X-Frame-Options"] == "DENY" and r.headers["X-Content-Type-Options"] == "nosniff"
    h = dbm.one(dbm.connect(app.config["DB_PATH"]), "SELECT password_hash FROM users")["password_hash"]
    assert PW not in h and h.startswith(("scrypt:", "pbkdf2:"))


# ---------------- roles
def test_viewer_is_read_only_but_can_analyse(app):
    mgr = make_client(app, "manager", "boss")
    viewer = make_client(app, "viewer", "guest")
    iid = viewer.get("/api/items").json[0]["id"]
    assert viewer.get("/api/dashboard").status_code == 200 and viewer.get("/model").status_code == 200
    assert viewer.post("/api/items", json={"name": "X"}).status_code == 403
    assert viewer.delete(f"/api/items/{iid}").status_code == 403
    assert viewer.post("/api/settings", json={"waste_alert_pct": 5}).status_code == 403
    assert viewer.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="received", quantity=5)).status_code == 403
    assert viewer.post("/api/model/retrain").status_code == 403
    assert viewer.post("/api/alerts/generate").status_code == 403
    body = {"item_id": iid, "service_date": "2026-07-02", "meal_slot": "Lunch"}
    assert viewer.post("/api/forecast", json=body).status_code == 200
    assert viewer.post("/api/optimize", json=body).status_code == 200
    assert viewer.post("/api/scenario", json={**body, "demand_pct": 10}).status_code == 200
    assert viewer.post("/api/policies", json={}).status_code == 200
    assert viewer.post("/api/optimize", json={**body, "override_qty": 10, "override_reason": "x"}).status_code == 403
    assert mgr.post("/api/optimize", json={**body, "override_qty": 10, "override_reason": "x"}).status_code == 200


def test_viewer_cannot_reach_user_management(app):
    viewer = make_client(app, "viewer", "guest")
    assert viewer.get("/users").status_code == 403
    assert viewer.get("/api/users").status_code == 403
    assert b'href="/users"' not in viewer.get("/").data
    assert b'href="/users"' in make_client(app, "manager", "boss").get("/").data


# ---------------- user management
def test_manager_user_crud_and_rules(app):
    cl = make_client(app, "manager", "boss")
    assert cl.post("/api/users", json={"username": "ann", "password": "longenough1", "role": "viewer"}).status_code == 201
    assert cl.post("/api/users", json={"username": "ANN", "password": "longenough1", "role": "viewer"}).status_code == 409
    for bad in [{"username": "a", "password": "longenough1"}, {"username": "bob", "password": "short"},
                {"username": "bob", "password": "longenough1", "role": "admin"}, {"username": "b o b", "password": "longenough1"}]:
        assert cl.post("/api/users", json=bad).status_code == 400
    users = {u["username"]: u for u in cl.get("/api/users").json}
    assert "password_hash" not in users["ann"] and users["ann"]["role"] == "viewer"
    assert cl.post(f"/api/users/{users['ann']['id']}/password", json={"password": "short"}).status_code == 400
    assert cl.post(f"/api/users/{users['ann']['id']}/password", json={"password": "brandnew123"}).status_code == 200
    assert login(raw_client(app), "ann", "brandnew123").status_code == 302
    assert cl.delete(f"/api/users/{users['boss']['id']}").status_code == 409                 # not yourself / last manager
    assert cl.delete(f"/api/users/{users['ann']['id']}").status_code == 200
    assert cl.delete("/api/users/99999").status_code == 404


def test_last_manager_cannot_be_deleted(app):
    a = make_client(app, "manager", "boss"); make_client(app, "manager", "boss2")
    ids = {u["username"]: u["id"] for u in a.get("/api/users").json}
    assert a.delete(f"/api/users/{ids['boss2']}").status_code == 200
    assert a.delete(f"/api/users/{ids['boss']}").status_code == 409


def test_change_own_password(app):
    cl = make_client(app, "viewer", "guest")
    assert cl.post("/api/me/password", json={"current": "nope", "new": "newpassword1"}).status_code == 400
    assert cl.post("/api/me/password", json={"current": PW, "new": "short"}).status_code == 400
    assert cl.post("/api/me/password", json={"current": PW, "new": "newpassword1"}).status_code == 200
    assert login(raw_client(app), "guest", "newpassword1").status_code == 302


# ---------------- first-run setup and environment bootstrap
def test_first_run_setup_screen(fresh):
    cl = raw_client(fresh)
    assert cl.get("/").status_code == 302 and cl.get("/").headers["Location"].endswith("/setup")
    assert cl.get("/api/items").status_code == 503
    assert cl.get("/setup").status_code == 200
    cl.get("/setup")
    with cl.session_transaction() as s:
        tok = s["csrf"]
    post = lambda **k: cl.post("/setup", data={"csrf_token": tok, **k})
    assert b"do not match" in post(username="owner", password="longenough1", confirm="different11").data
    assert b"at least 8" in post(username="owner", password="short", confirm="short").data
    assert post(username="owner", password="longenough1", confirm="longenough1").status_code == 302
    assert cl.get("/api/me").json == {"id": 1, "username": "owner", "role": "manager"}
    assert cl.get("/setup").status_code == 302                                  # setup is closed once a user exists


def test_environment_bootstrap(tmp_path, env, monkeypatch):
    shutil.copy(env["db"], tmp_path / "t.db")
    monkeypatch.setenv("CANTEENIQ_ADMIN_USER", "envadmin"); monkeypatch.setenv("CANTEENIQ_ADMIN_PASSWORD", "envpassword1")
    monkeypatch.setenv("CANTEENIQ_VIEWER_USER", "envview"); monkeypatch.setenv("CANTEENIQ_VIEWER_PASSWORD", "viewpassword1")
    app = create_app({"DB_PATH": tmp_path / "t.db", "MODEL_DIR": env["models"], "TESTING": True})
    assert login(raw_client(app), "envadmin", "envpassword1").status_code == 302
    v = raw_client(app); login(v, "envview", "viewpassword1")
    assert v.get("/api/me").json["role"] == "viewer"


def test_secret_key_from_env_or_file(tmp_path, env, monkeypatch):
    shutil.copy(env["db"], tmp_path / "t.db")
    monkeypatch.delenv("CANTEENIQ_SECRET_KEY", raising=False)
    a = create_app({"DB_PATH": tmp_path / "t.db", "MODEL_DIR": env["models"]})
    assert len(a.config["SECRET_KEY"]) >= 32 and (tmp_path / "secret.key").exists()
    assert a.config["SECRET_KEY"] != "dev-only-change-me"
    monkeypatch.setenv("CANTEENIQ_SECRET_KEY", "from-environment-value")
    b = create_app({"DB_PATH": tmp_path / "t.db", "MODEL_DIR": env["models"]})
    assert b.config["SECRET_KEY"] == "from-environment-value"
