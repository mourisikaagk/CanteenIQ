import sys, io
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import generate_data
from canteeniq import db as dbm, ml
from canteeniq.app import create_app


@pytest.fixture(scope="session")
def env(tmp_path_factory):
    """Small reproducible world: 150 days of SYNTHETIC data, a trained model, temp DB (own data partition)."""
    root = tmp_path_factory.mktemp("ciq")
    df, cal = generate_data.generate(end_date="2026-06-30", days=150, seed=7)
    df.to_csv(root / "h.csv", index=False); cal.to_csv(root / "c.csv", index=False)
    conn = dbm.init_db(root / "t.db")
    dbm.seed_synthetic(conn, root / "h.csv", root / "c.csv")
    meta = ml.train_and_evaluate(conn, root / "models", log_note="pytest")
    conn.close()
    return {"root": root, "db": root / "t.db", "models": root / "models", "meta": meta, "df": df}


@pytest.fixture()
def app(env, tmp_path):
    import shutil
    dbp = tmp_path / "t.db"; shutil.copy(env["db"], dbp)       # fresh copy per test
    a = create_app({"DB_PATH": dbp, "MODEL_DIR": env["models"], "TESTING": True})
    return a


PW = "TestPass123"


def make_client(app, role="manager", username=None, create=True):
    """A test client that is signed in (and sends the CSRF header automatically)."""
    username = username or f"{role}_user"
    if create:
        c = dbm.connect(app.config["DB_PATH"])
        try:
            dbm.create_user(c, username, PW, role)
        except ValueError:
            pass
        c.close()
    cl = app.test_client()
    cl.get("/login")
    with cl.session_transaction() as s:
        tok = s["csrf"]
    r = cl.post("/login", data={"username": username, "password": PW, "csrf_token": tok})
    assert r.status_code == 302, "test login failed"
    with cl.session_transaction() as s:
        cl.environ_base["HTTP_X_CSRF_TOKEN"] = s["csrf"]
    return cl


@pytest.fixture()
def client(app):
    return make_client(app)


@pytest.fixture()
def conn(app):
    c = dbm.connect(app.config["DB_PATH"]); yield c; c.close()
