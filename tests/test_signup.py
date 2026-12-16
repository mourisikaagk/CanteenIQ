"""Invite-code sign-up."""
import time
import pytest
from canteeniq import db as dbm
from conftest import make_client, PW


def anon(app):
    return app.test_client()


def signup(app, code, username="newbie", password="longenough1", confirm=None, email="", cl=None):
    cl = cl or anon(app); cl.get("/signup")
    with cl.session_transaction() as s:
        t = s["csrf"]
    return cl, cl.post("/signup", data={"invite_code": code, "username": username, "password": password,
                                        "confirm": password if confirm is None else confirm, "email": email, "csrf_token": t})


def invite(mgr, **kw):
    return mgr.post("/api/invites", json=kw).json["code"]


def test_signup_page_and_login_link(app):
    make_client(app, "manager", "boss")
    assert anon(app).get("/signup").status_code == 200 and b"Create account" in anon(app).get("/login").data


def test_valid_code_creates_read_only_viewer_and_signs_in(app):
    mgr = make_client(app, "manager", "boss"); code = invite(mgr)
    assert len(code) == 14 and code.count("-") == 2
    cl, r = signup(app, code.lower(), email="new@example.com")                 # case-insensitive
    assert r.status_code == 302
    me = cl.get("/api/me").json
    assert me["username"] == "newbie" and me["role"] == "viewer"
    assert cl.get("/api/dashboard").status_code == 200
    with cl.session_transaction() as s:
        cl.environ_base["HTTP_X_CSRF_TOKEN"] = s["csrf"]
    assert cl.post("/api/items", json={"name": "x"}).status_code == 403          # read-only
    assert cl.get("/users").status_code == 403 and cl.post("/api/invites", json={}).status_code == 403
    assert any(a["action"] == "signup" for a in mgr.get("/api/audit").json)


def test_wrong_code_gets_generic_error_and_account_not_created(app):
    mgr = make_client(app, "manager", "boss"); invite(mgr)
    _, r = signup(app, "AAAA-BBBB-CCCC")
    assert r.status_code == 200 and b"Invalid or expired invite code" in r.data
    assert "newbie" not in str(mgr.get("/api/users").json)
    assert any(a["action"] == "signup_failed" for a in mgr.get("/api/audit").json)


def test_code_is_single_use_by_default_and_multi_use_when_set(app):
    mgr = make_client(app, "manager", "boss")
    one = invite(mgr, uses=1)
    assert signup(app, one, "user1")[1].status_code == 302
    assert b"Invalid or expired" in signup(app, one, "user2")[1].data
    many = invite(mgr, uses=2)
    assert signup(app, many, "user3")[1].status_code == 302 and signup(app, many, "user4")[1].status_code == 302
    assert b"Invalid or expired" in signup(app, many, "user5")[1].data


def test_failed_validation_does_not_burn_the_code(app):
    mgr = make_client(app, "manager", "boss"); code = invite(mgr, uses=1)
    assert b"do not match" in signup(app, code, "okname", confirm="different1")[1].data
    assert b"at least 8" in signup(app, code, "okname", password="short")[1].data
    assert b"letters, digits" in signup(app, code, "bad name!")[1].data
    assert b"valid email" in signup(app, code, "okname", email="nope")[1].data
    assert mgr.get("/api/invites").json[0]["uses_left"] == 1
    assert signup(app, code, "okname")[1].status_code == 302                      # still works afterwards
    assert b"already exists" in signup(app, invite(mgr), "okname")[1].data         # duplicate username


def test_expired_and_revoked_codes_are_rejected(app):
    mgr = make_client(app, "manager", "boss")
    c = dbm.connect(app.config["DB_PATH"])
    exp, rev = invite(mgr), invite(mgr)
    ids = {i["id"] for i in mgr.get("/api/invites").json}
    c.execute("UPDATE invite_codes SET expires=? WHERE id=?", (time.time() - 5, min(ids))); c.commit()
    assert b"Invalid or expired" in signup(app, exp, "expired1")[1].data
    assert mgr.delete(f"/api/invites/{max(ids)}").status_code == 200
    assert b"Invalid or expired" in signup(app, rev, "revoked1")[1].data
    states = {i["id"]: i["status"] for i in mgr.get("/api/invites").json}
    assert states[min(ids)] == "expired" and states[max(ids)] == "revoked"
    assert mgr.delete("/api/invites/9999").status_code == 404


def test_codes_are_stored_hashed_and_never_listed(app):
    mgr = make_client(app, "manager", "boss"); code = invite(mgr)
    raw = dbm.one(dbm.connect(app.config["DB_PATH"]), "SELECT code_hash FROM invite_codes")["code_hash"]
    assert code not in raw and len(raw) == 64
    assert code not in str(mgr.get("/api/invites").json)


def test_invite_parameter_validation(app):
    mgr = make_client(app, "manager", "boss")
    for bad in ({"days": 0}, {"days": 500}, {"uses": 0}, {"uses": 1000}, {"days": "x"}):
        assert mgr.post("/api/invites", json=bad).status_code == 400


def test_guessing_is_rate_limited(app):
    mgr = make_client(app, "manager", "boss"); good = invite(mgr)
    cl = anon(app)
    for _ in range(10):
        signup(app, "WRONG-CODE-0000", "guess", cl=cl)
    _, r = signup(app, good, "legit", cl=cl)                                       # even the right code is blocked now
    assert b"Too many failed attempts" in r.data and "legit" not in str(mgr.get("/api/users").json)


def test_signup_closed_until_first_manager_exists(app):
    r = anon(app).get("/signup")
    assert r.status_code == 302 and r.headers["Location"].endswith("/setup")
