"""One-shot setup: (re)generate synthetic data if missing, create the database, load the data, train the model.
    python setup_project.py            -> uses existing CSV if present
    python setup_project.py --reset    -> deletes the database and rebuilds everything"""
import sys, subprocess
from pathlib import Path
from canteeniq import db, ml
from canteeniq.config import Config

if "--reset" in sys.argv and Config.DB_PATH.exists():
    import sqlite3, shutil, datetime
    c = sqlite3.connect(str(Config.DB_PATH))
    try:
        users = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        genuine = c.execute("SELECT COUNT(*) FROM demand_records WHERE data_origin != 'synthetic'").fetchone()[0]
    except sqlite3.Error:
        users = genuine = 0
    c.close()
    if (users or genuine) and "--force" not in sys.argv:
        sys.exit(f"REFUSED: the database holds {users} user(s) and {genuine} genuine record(s) that --reset would delete.\n"
                 "Make a backup (python admin_tools.py backup) and add --force if you really want to wipe it.")
    if Config.DB_PATH.stat().st_size:
        keep = Config.DB_PATH.with_name(f"before_reset_{datetime.datetime.now():%Y%m%d_%H%M%S}.db")
        shutil.copy2(Config.DB_PATH, keep); print("Safety copy of the old database:", keep)
    Config.DB_PATH.unlink()
if not Config.SYNTH_CSV.exists():
    print("Generating synthetic data ..."); subprocess.run([sys.executable, "generate_data.py"], check=True)
conn = db.init_db(Config.DB_PATH)
if db.one(conn, "SELECT COUNT(*) n FROM demand_records")["n"] == 0:
    n = db.seed_synthetic(conn, Config.SYNTH_CSV, Config.SYNTH_CAL)
    print(f"Loaded {n:,} SYNTHETIC records (data_origin='synthetic').")
if "--no-train" not in sys.argv:
    meta = ml.train_and_evaluate(conn, Config.MODEL_DIR, log_note="initial setup")
    print("Model trained:", meta["model_name"], meta["model_version"])
print("Setup complete. Start the app with:  python run.py")
print("First visit: the app asks you to create the MANAGER account (or set CANTEENIQ_ADMIN_USER / CANTEENIQ_ADMIN_PASSWORD first).")
