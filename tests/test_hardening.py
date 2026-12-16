"""Audit log, password reset by email, email accounts, backup/restore, admin CLI, HTTPS mode, safer setup."""
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
import pytest
from canteeniq import db as dbm, mail
from canteeniq.app import create_app
from conftest import make_client, PW

ROOT = Path(__file__).resolve().parent.parent


def anon(app):
    return app.test_client()


def post_login(cl, u, p):
    cl.get("/login")
    with cl.session_transaction() as s:
        t = s["csrf"]
    return cl.post("/login", data={"username": u, "password": p, "csrf_token": t})


# ---------------- audit log
def test_audit_records_events_without_secrets(app):
    mgr = make_client(app, "manager", "boss")
    post_login(anon(app), "boss", "wrongwrong1")
    iid = mgr.get("/api/items").json[0]["id"]
    mgr.post("/api/inventory/txn", json=dict(item_id=iid, txn_type="received", quantity=5, note="SECRET-NOTE"))
    viewer = make_client(app, "viewer", "guest")
    viewer.post("/api/items", json={"name": "x"})                                        # denied
    log = mgr.get("/api/audit").json
    acts = [(r["username"], r["action"]) for r in log]
    assert ("boss", "login") in acts and ("boss", "login_failed") in acts and ("boss", "change") in acts and ("guest", "denied") in acts
    blob = str(log)
    assert PW not in blob and "wrongwrong1" not in blob and "SECRET-NOTE" not in blob
    assert [r for r in mgr.get("/api/audit?q=denied").json if r["action"] == "denied"]
    csv = mgr.get("/api/audit?format=csv"); assert csv.status_code == 200 and b"action" in csv.data


def test_lockout_is_logged_and_audit_is_manager_only(app):
    mgr = make_client(app, "manager", "boss"); viewer = make_client(app, "viewer", "guest")
    for _ in range(5):
        post_login(anon(app), "guest", "badbadbad1")
    assert any(r["action"] == "account_locked" for r in mgr.get("/api/audit").json)
    assert viewer.get("/api/audit").status_code == 403 and viewer.get("/audit").status_code == 403
    assert mgr.get("/audit").status_code == 200 and b'href="/audit"' in mgr.get("/").data and b'href="/audit"' not in viewer.get("/").data


def test_user_management_is_audited(app):
    mgr = make_client(app, "manager", "boss")
    uid = mgr.post("/api/users", json={"username": "ann", "password": "longenough1"}).json["id"]
    mgr.post(f"/api/users/{uid}/password", json={"password": "another12345"}); mgr.delete(f"/api/users/{uid}")
    acts = {r["action"] for r in mgr.get("/api/audit").json}
    assert {"user_created", "password_reset_by_manager", "user_deleted"} <= acts


# ---------------- email accounts
def test_email_validation_and_uniqueness(app):
    mgr = make_client(app, "manager", "boss")
    ok = {"username": "ann", "password": "longenough1", "email": "ann@example.com"}
    assert mgr.post("/api/users", json=ok).status_code == 201
    assert mgr.post("/api/users", json={**ok, "username": "bob"}).status_code == 409          # same email
    assert mgr.post("/api/users", json={**ok, "username": "bob", "email": "not-an-email"}).status_code == 400
    assert mgr.post("/api/me/email", json={"email": "boss@example.com", "current": "wrong"}).status_code == 400
    assert mgr.post("/api/me/email", json={"email": "boss@example.com", "current": PW}).status_code == 200
    assert mgr.post("/api/me/email", json={"email": "ANN@example.com", "current": PW}).status_code == 409


# ---------------- password reset by email
@pytest.fixture()
def smtp(monkeypatch):
    sent = []
    monkeypatch.setenv("CANTEENIQ_SMTP_HOST", "smtp.test"); monkeypatch.setenv("CANTEENIQ_SMTP_FROM", "noreply@test")
    monkeypatch.setattr(mail, "send_email", lambda to, subject, body: sent.append((to, body)))
    return sent


def request_reset(app, ident):
    cl = anon(app); cl.get("/forgot")
    with cl.session_transaction() as s:
        t = s["csrf"]
    return cl, cl.post("/forgot", data={"identifier": ident, "csrf_token": t})


def token_from(body):
    return re.search(r"/reset/([\w-]+)", body).group(1)


def test_reset_flow_end_to_end(app, smtp):
    c = dbm.connect(app.config["DB_PATH"]); dbm.create_user(c, "ann", PW, "viewer", "ann@example.com")
    r = request_reset(app, "ann")[1]
    assert r.status_code == 200 and b"If that account exists" in r.data and len(smtp) == 1 and smtp[0][0] == "ann@example.com"
    tok = token_from(smtp[0][1])
    cl = anon(app)
    assert cl.get(f"/reset/{tok}").status_code == 200
    cl.get(f"/reset/{tok}")
    with cl.session_transaction() as s:
        t = s["csrf"]
    assert b"do not match" in cl.post(f"/reset/{tok}", data={"password": "newpassword1", "confirm": "x", "csrf_token": t}).data
    assert b"at least 8" in cl.post(f"/reset/{tok}", data={"password": "short", "confirm": "short", "csrf_token": t}).data
    assert cl.post(f"/reset/{tok}", data={"password": "newpassword1", "confirm": "newpassword1", "csrf_token": t}).status_code == 302
    assert post_login(anon(app), "ann", "newpassword1").status_code == 302
    assert post_login(anon(app), "ann", PW).status_code == 200                                # old password dead
    assert anon(app).get(f"/reset/{tok}").status_code == 400                                  # single use
    assert any(r["action"] == "password_reset_completed" for r in make_client(app).get("/api/audit").json)


def test_reset_by_email_address_and_unlocks_account(app, smtp):
    c = dbm.connect(app.config["DB_PATH"]); dbm.create_user(c, "ann", PW, "viewer", "ann@example.com")
    for _ in range(5):
        post_login(anon(app), "ann", "badbadbad1")
    request_reset(app, "ANN@example.com")
    tok = token_from(smtp[0][1]); cl = anon(app); cl.get(f"/reset/{tok}")
    with cl.session_transaction() as s:
        t = s["csrf"]
    cl.post(f"/reset/{tok}", data={"password": "newpassword1", "confirm": "newpassword1", "csrf_token": t})
    assert post_login(anon(app), "ann", "newpassword1").status_code == 302                   # no 5-minute wait


def test_reset_gives_same_answer_for_unknown_users_and_sends_nothing(app, smtp):
    dbm.create_user(dbm.connect(app.config["DB_PATH"]), "noemail", PW, "viewer")
    a = request_reset(app, "nobody")[1]
    b = request_reset(app, "noemail")[1]
    assert a.status_code == b.status_code == 200 and b"If that account exists" in a.data and b"If that account exists" in b.data
    assert smtp == []


def test_reset_rate_limit_expiry_and_garbage_tokens(app, smtp):
    c = dbm.connect(app.config["DB_PATH"]); dbm.create_user(c, "ann", PW, "viewer", "ann@example.com")
    for _ in range(6):
        request_reset(app, "ann")
    assert len(smtp) == 3
    tok = token_from(smtp[0][1])
    c.execute("UPDATE password_resets SET expires=?", (time.time() - 1,)); c.commit()
    assert anon(app).get(f"/reset/{tok}").status_code == 400 and anon(app).get("/reset/garbage").status_code == 400


def test_reset_page_explains_when_email_not_configured(app, monkeypatch):
    monkeypatch.delenv("CANTEENIQ_SMTP_HOST", raising=False)
    dbm.create_user(dbm.connect(app.config["DB_PATH"]), "ann", PW, "viewer")
    assert b"Email is not configured" in anon(app).get("/forgot").data
    assert b"Forgot password?" in anon(app).get("/login").data


# ---------------- backup
def test_backup_download_is_valid_and_manager_only(app, tmp_path):
    mgr = make_client(app, "manager", "boss"); viewer = make_client(app, "viewer", "guest")
    r = mgr.get("/api/backup")
    assert r.status_code == 200 and r.data.startswith(b"SQLite format 3")
    f = tmp_path / "b.db"; f.write_bytes(r.data)
    assert sqlite3.connect(str(f)).execute("SELECT COUNT(*) FROM demand_records").fetchone()[0] > 1000
    assert viewer.get("/api/backup").status_code == 403
    assert any(x["action"] == "backup_downloaded" for x in mgr.get("/api/audit").json)


# ---------------- HTTPS mode
def test_https_redirect_and_hsts(app, monkeypatch):
    dbm.create_user(dbm.connect(app.config["DB_PATH"]), "ann", PW, "viewer")
    monkeypatch.setenv("CANTEENIQ_HTTPS", "1")
    cl = app.test_client()
    r = cl.get("/login"); assert r.status_code == 301 and r.headers["Location"].startswith("https://")
    s = cl.get("/login", base_url="https://localhost")
    assert s.status_code == 200 and "max-age" in s.headers["Strict-Transport-Security"]


# ---------------- admin tool
def test_admin_tools_cli(tmp_path, env):
    import admin_tools
    db = tmp_path / "x.db"; shutil.copy(env["db"], db)
    run = lambda *a: admin_tools.main(["--db", str(db), *a])
    assert run("--password", "firstpass123", "create", "rootadmin", "--role", "manager", "--email", "r@example.com") == 0
    c = dbm.connect(db); c.execute("UPDATE users SET failed_attempts=3, locked_until=?", (time.time() + 999,)); c.commit()
    assert run("--password", "secondpass123", "reset", "rootadmin") == 0
    assert dbm.one(c, "SELECT locked_until l FROM users")["l"] == 0
    app = create_app({"DB_PATH": db, "MODEL_DIR": env["models"]})
    assert post_login(app.test_client(), "rootadmin", "secondpass123").status_code == 302
    with pytest.raises(SystemExit):
        run("delete", "rootadmin")                                                           # last manager
    with pytest.raises(SystemExit):
        run("--password", "short", "reset", "rootadmin")
    out = tmp_path / "copy.db"; assert run("backup", str(out)) == 0 and out.exists()
    run("--password", "viewerpass123", "create", "view1")
    assert run("restore", str(out)) == 0 and list(tmp_path.glob("before_restore_*.db"))     # safety copy made
    assert "view1" not in str(dbm.rows(dbm.connect(db), "SELECT username FROM users"))


def test_old_database_is_upgraded_in_place(tmp_path):
    f = tmp_path / "old.db"; c = sqlite3.connect(str(f))
    c.execute("CREATE TABLE users(id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL UNIQUE COLLATE NOCASE, password_hash TEXT NOT NULL, role TEXT NOT NULL, failed_attempts INTEGER NOT NULL DEFAULT 0, locked_until REAL NOT NULL DEFAULT 0, created_at TEXT)")
    c.execute("INSERT INTO users(username,password_hash,role) VALUES('old','x','manager')"); c.commit(); c.close()
    conn = dbm.init_db(f)
    assert "email" in [r[1] for r in conn.execute("PRAGMA table_info(users)")]
    assert dbm.one(conn, "SELECT username FROM users")["username"] == "old"


# ---------------- setup_project safety
def run_setup(db, *args):
    env = {**__import__("os").environ, "CANTEENIQ_DB_PATH": str(db), "CANTEENIQ_MODEL_DIR": str(db.parent / "m")}
    return subprocess.run([sys.executable, "setup_project.py", "--no-train", *args], cwd=ROOT, env=env, capture_output=True, text=True)


def test_setup_reset_refuses_to_delete_users_without_force(tmp_path):
    db = tmp_path / "keep.db"; conn = dbm.init_db(db); dbm.create_user(conn, "boss", PW, "manager"); conn.close()
    r = run_setup(db, "--reset")
    assert r.returncode != 0 and "REFUSED" in (r.stdout + r.stderr)
    assert dbm.one(dbm.connect(db), "SELECT COUNT(*) n FROM users")["n"] == 1
    r = run_setup(db, "--reset", "--force")
    assert r.returncode == 0 and list(tmp_path.glob("before_reset_*.db"))                   # forced, but a copy was kept
    assert dbm.one(dbm.connect(db), "SELECT COUNT(*) n FROM users")["n"] == 0


def test_serve_entry_points_import():
    import serve, wsgi
    assert callable(serve.serve) and wsgi.app is not None
