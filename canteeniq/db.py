"""SQLite layer: schema, connection helper, settings, seeding."""
import re
import sqlite3
from werkzeug.security import generate_password_hash
from pathlib import Path
import pandas as pd
from .config import DEFAULT_SETTINGS

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS food_items(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE COLLATE NOCASE,
  selling_price REAL NOT NULL CHECK(selling_price > 0),
  prep_cost REAL NOT NULL CHECK(prep_cost >= 0),
  capacity INTEGER NOT NULL CHECK(capacity > 0),
  perishability REAL NOT NULL CHECK(perishability >= 0 AND perishability <= 1),
  shelf_life_hours INTEGER NOT NULL DEFAULT 6 CHECK(shelf_life_hours > 0),
  shortage_penalty REAL NOT NULL DEFAULT 0 CHECK(shortage_penalty >= 0),
  active INTEGER NOT NULL DEFAULT 1,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS demand_records(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  service_date TEXT NOT NULL,
  meal_slot TEXT NOT NULL CHECK(meal_slot IN ('Breakfast','Lunch')),
  item_id INTEGER NOT NULL REFERENCES food_items(id) ON DELETE CASCADE,
  units_prepared INTEGER NOT NULL CHECK(units_prepared >= 0),
  units_sold INTEGER NOT NULL CHECK(units_sold >= 0),
  leftover_units INTEGER NOT NULL CHECK(leftover_units >= 0),
  other_disposal INTEGER NOT NULL DEFAULT 0 CHECK(other_disposal >= 0),
  price_band TEXT NOT NULL DEFAULT 'Mid' CHECK(price_band IN ('Low','Mid','High')),
  event_flag INTEGER NOT NULL DEFAULT 0 CHECK(event_flag IN (0,1)),
  exam_flag INTEGER NOT NULL DEFAULT 0 CHECK(exam_flag IN (0,1)),
  day_type TEXT NOT NULL CHECK(day_type IN ('Weekday','Weekend')),
  weather TEXT NOT NULL DEFAULT 'Sunny' CHECK(weather IN ('Sunny','Cloudy','Rainy')),
  stockout_flag INTEGER NOT NULL DEFAULT 0 CHECK(stockout_flag IN (0,1)),
  demand_estimate REAL,                    -- filled at training time (censoring-aware)
  true_demand_synthetic REAL,              -- synthetic ground truth, evaluation only
  data_origin TEXT NOT NULL CHECK(data_origin IN ('synthetic','observed','manual','import')),
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(service_date, meal_slot, item_id));
CREATE INDEX IF NOT EXISTS ix_demand_date ON demand_records(service_date);
CREATE TABLE IF NOT EXISTS event_calendar(
  service_date TEXT PRIMARY KEY,
  event_flag INTEGER NOT NULL DEFAULT 0 CHECK(event_flag IN (0,1)),
  exam_flag INTEGER NOT NULL DEFAULT 0 CHECK(exam_flag IN (0,1)),
  closed INTEGER NOT NULL DEFAULT 0 CHECK(closed IN (0,1)),
  note TEXT DEFAULT '', data_origin TEXT NOT NULL DEFAULT 'manual');
CREATE TABLE IF NOT EXISTS inventory(
  item_id INTEGER PRIMARY KEY REFERENCES food_items(id) ON DELETE CASCADE,
  current_stock REAL NOT NULL DEFAULT 0 CHECK(current_stock >= 0),
  reorder_level REAL NOT NULL DEFAULT 0 CHECK(reorder_level >= 0),
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS inventory_transactions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  item_id INTEGER NOT NULL REFERENCES food_items(id) ON DELETE CASCADE,
  txn_date TEXT NOT NULL,
  txn_type TEXT NOT NULL CHECK(txn_type IN ('opening','received','consumed','adjustment','reconciliation')),
  quantity REAL NOT NULL, balance_after REAL NOT NULL, note TEXT DEFAULT '',
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS forecasts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  item_id INTEGER NOT NULL REFERENCES food_items(id) ON DELETE CASCADE,
  service_date TEXT NOT NULL, meal_slot TEXT NOT NULL,
  predicted REAL NOT NULL, lower REAL, upper REAL,
  model_name TEXT, model_version TEXT, event_flag INTEGER, exam_flag INTEGER, weather TEXT);
CREATE TABLE IF NOT EXISTS recommendations(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  item_id INTEGER NOT NULL REFERENCES food_items(id) ON DELETE CASCADE,
  service_date TEXT NOT NULL, meal_slot TEXT NOT NULL,
  predicted REAL, recommended_prep INTEGER, expected_excess REAL, expected_shortage REAL,
  expected_cost REAL, params_json TEXT, explanation TEXT,
  override_qty INTEGER, override_reason TEXT, override_cost REAL);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  alert_type TEXT NOT NULL, severity TEXT NOT NULL CHECK(severity IN ('info','warning','critical')),
  item_id INTEGER REFERENCES food_items(id) ON DELETE CASCADE,
  message TEXT NOT NULL, reason TEXT NOT NULL, resolved INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS scenario_results(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  item_id INTEGER NOT NULL REFERENCES food_items(id) ON DELETE CASCADE,
  service_date TEXT, meal_slot TEXT, params_json TEXT, base_json TEXT, scenario_json TEXT,
  is_simulated INTEGER NOT NULL DEFAULT 1 CHECK(is_simulated = 1));
CREATE TABLE IF NOT EXISTS model_evaluations(
  id INTEGER PRIMARY KEY AUTOINCREMENT, trained_at TEXT, model_version TEXT,
  model_name TEXT, split TEXT, mae REAL, rmse REAL, wape REAL, n_rows INTEGER,
  period_start TEXT, period_end TEXT, selected INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT NOT NULL UNIQUE COLLATE NOCASE,
  password_hash TEXT NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('manager','viewer')),
  email TEXT,
  failed_attempts INTEGER NOT NULL DEFAULT 0,
  locked_until REAL NOT NULL DEFAULT 0,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS invite_codes(
  id INTEGER PRIMARY KEY AUTOINCREMENT, code_hash TEXT NOT NULL UNIQUE,
  expires REAL NOT NULL, uses_left INTEGER NOT NULL CHECK(uses_left >= 0),
  revoked INTEGER NOT NULL DEFAULT 0, created_by TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS audit_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT CURRENT_TIMESTAMP,
  username TEXT, action TEXT NOT NULL, detail TEXT, ip TEXT);
CREATE INDEX IF NOT EXISTS ix_audit_ts ON audit_log(ts);
CREATE TABLE IF NOT EXISTS password_resets(
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  token_hash TEXT NOT NULL UNIQUE, expires REAL NOT NULL, used INTEGER NOT NULL DEFAULT 0,
  created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS import_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  filename TEXT, rows_total INTEGER, rows_imported INTEGER, rows_rejected INTEGER, report_json TEXT);
"""


def connect(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(path):
    conn = connect(path)
    conn.executescript(SCHEMA)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(users)")]
    if "email" not in cols:                                   # upgrade older databases in place
        conn.execute("ALTER TABLE users ADD COLUMN email TEXT")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_users_email ON users(email COLLATE NOCASE) WHERE email IS NOT NULL")
    conn.execute("DELETE FROM audit_log WHERE ts < datetime('now','-365 days')")
    for k, v in DEFAULT_SETTINGS.items():
        conn.execute("INSERT OR IGNORE INTO settings(key,value) VALUES(?,?)", (k, v))
    conn.commit()
    return conn


def rows(conn, sql, args=()):
    return [dict(r) for r in conn.execute(sql, args).fetchall()]


def one(conn, sql, args=()):
    r = conn.execute(sql, args).fetchone()
    return dict(r) if r else None


def get_settings(conn):
    return {r["key"]: r["value"] for r in conn.execute("SELECT key,value FROM settings")}


def set_setting(conn, key, value):
    conn.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                 (key, str(value)))
    conn.commit()


def seed_synthetic(conn, csv_path, cal_path=None):
    """Load the synthetic CSV into the DB.  Every row stays labelled data_origin='synthetic'."""
    df = pd.read_csv(csv_path)
    items = df.groupby("item").agg(price=("price", "first"), cost=("prep_cost", "first"),
                                   cap=("capacity", "first"), per=("perishability_score", "first")).reset_index()
    for r in items.itertuples():
        conn.execute("""INSERT OR IGNORE INTO food_items(name,selling_price,prep_cost,capacity,perishability,
                        shelf_life_hours,shortage_penalty) VALUES(?,?,?,?,?,?,?)""",
                     (r.item, float(r.price), float(r.cost), int(r.cap), float(r.per),
                      8 if r.per < 0.2 else 5, round(0.25 * float(r.price), 2)))
        iid = one(conn, "SELECT id FROM food_items WHERE name=?", (r.item,))["id"]
        conn.execute("INSERT OR IGNORE INTO inventory(item_id,current_stock,reorder_level) VALUES(?,?,?)",
                     (iid, 0, round(0.2 * int(r.cap))))
    ids = {r["name"]: r["id"] for r in rows(conn, "SELECT id,name FROM food_items")}
    recs = [(r.date, r.meal_slot, ids[r.item], int(r.prepared), int(r.sold), int(r.leftover),
             int(getattr(r, "other_disposal", 0)), r.price_band, int(r.event_flag), int(r.exam_flag), r.day_type,
             r.weather, int(r.stockout_flag), float(r.true_demand_synthetic), "synthetic")
            for r in df.itertuples()]
    conn.executemany("""INSERT OR IGNORE INTO demand_records(service_date,meal_slot,item_id,units_prepared,units_sold,
        leftover_units,other_disposal,price_band,event_flag,exam_flag,day_type,weather,stockout_flag,
        true_demand_synthetic,data_origin) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", recs)
    if cal_path and Path(cal_path).exists():
        cal = pd.read_csv(cal_path).fillna("")
        conn.executemany("INSERT OR IGNORE INTO event_calendar(service_date,event_flag,exam_flag,closed,note,data_origin)"
                         " VALUES(?,?,?,?,?,?)",
                         [(r.date, int(r.event_flag), int(r.exam_flag), int(r.closed), r.note, "synthetic")
                          for r in cal.itertuples()])
    conn.commit()
    return len(recs)


USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def clean_email(email):
    email = (email or "").strip()
    if not email:
        return None
    if len(email) > 120 or not EMAIL_RE.match(email):
        raise ValueError("Enter a valid email address")
    return email


def audit(conn, username, action, detail="", ip=""):
    conn.execute("INSERT INTO audit_log(username,action,detail,ip) VALUES(?,?,?,?)",
                 (username, action, str(detail)[:300], ip or ""))
    conn.commit()


def validate_new_credentials(username, password, role):
    if not USERNAME_RE.match(username or ""):
        raise ValueError("Username must be 3-32 characters: letters, digits, dot, dash or underscore")
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    if role not in ("manager", "viewer"):
        raise ValueError("Role must be manager or viewer")


def create_user(conn, username, password, role="viewer", email=None):
    """Passwords are stored only as salted hashes (werkzeug scrypt)."""
    validate_new_credentials(username, password, role)
    email = clean_email(email)
    try:
        cur = conn.execute("INSERT INTO users(username,password_hash,role,email) VALUES(?,?,?,?)",
                           (username, generate_password_hash(password), role, email))
    except sqlite3.IntegrityError as e:
        raise ValueError("That email is already used by another account" if "email" in str(e).lower() else "That username already exists")
    conn.commit()
    return cur.lastrowid
