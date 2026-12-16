"""Server-side admin tool - works even when nobody can sign in (it talks to the database file directly).
    python admin_tools.py users                    list accounts
    python admin_tools.py create NAME [--role manager|viewer] [--email E]   (asks for the password)
    python admin_tools.py reset NAME               set a new password and unlock the account
    python admin_tools.py delete NAME
    python admin_tools.py backup [FILE]            copy the database safely
    python admin_tools.py restore FILE             replace the database (STOP the app first; a safety copy is made)
Database location: instance/canteeniq.db, or the CANTEENIQ_DB_PATH environment variable."""
import argparse, datetime as dt, getpass, shutil, sqlite3, sys
from pathlib import Path
from werkzeug.security import generate_password_hash
from canteeniq import db as dbm
from canteeniq.config import Config


def ask_password():
    p1 = getpass.getpass("New password (min 8 characters): ")
    if p1 != getpass.getpass("Repeat password: "):
        sys.exit("Passwords do not match.")
    return p1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(Config.DB_PATH))
    ap.add_argument("--password", help="(avoid: visible in shell history) supply the password non-interactively")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("users")
    c = sub.add_parser("create"); c.add_argument("name"); c.add_argument("--role", default="viewer"); c.add_argument("--email")
    for n in ("reset", "delete"):
        sub.add_parser(n).add_argument("name")
    sub.add_parser("backup").add_argument("file", nargs="?")
    sub.add_parser("restore").add_argument("file")
    a = ap.parse_args(argv)
    db = Path(a.db)
    if a.cmd == "backup":
        out = Path(a.file or db.parent / f"canteeniq_backup_{dt.datetime.now():%Y%m%d_%H%M%S}.db")
        src, dst = sqlite3.connect(str(db)), sqlite3.connect(str(out)); src.backup(dst); dst.close(); src.close()
        print("Backup written to", out); return 0
    if a.cmd == "restore":
        src = Path(a.file)
        sqlite3.connect(str(src)).execute("SELECT COUNT(*) FROM demand_records").fetchone()     # must be a CanteenIQ database
        if db.exists():
            keep = db.with_name(f"before_restore_{dt.datetime.now():%Y%m%d_%H%M%S}.db"); shutil.copy2(db, keep); print("Safety copy:", keep)
        shutil.copy2(src, db); print("Restored from", src); return 0
    conn = dbm.init_db(db)
    if a.cmd == "users":
        for u in dbm.rows(conn, "SELECT username, role, email, created_at FROM users ORDER BY username"):
            print(f"{u['username']:20s} {u['role']:8s} {u['email'] or '-':30s} {u['created_at']}")
        return 0
    if a.cmd == "create":
        try:
            dbm.create_user(conn, a.name, a.password or ask_password(), a.role, a.email)
        except ValueError as e:
            sys.exit(f"Error: {e}")
        dbm.audit(conn, "admin_tools", "user_created", a.name); print("User created."); return 0
    row = dbm.one(conn, "SELECT * FROM users WHERE username=? COLLATE NOCASE", (a.name,))
    if not row:
        sys.exit("No such user.")
    if a.cmd == "reset":
        pw = a.password or ask_password()
        try:
            dbm.validate_new_credentials(row["username"], pw, row["role"])
        except ValueError as e:
            sys.exit(f"Error: {e}")
        conn.execute("UPDATE users SET password_hash=?, failed_attempts=0, locked_until=0 WHERE id=?", (generate_password_hash(pw), row["id"])); conn.commit()
        dbm.audit(conn, "admin_tools", "password_reset", a.name); print("Password reset and account unlocked."); return 0
    if a.cmd == "delete":
        if row["role"] == "manager" and dbm.one(conn, "SELECT COUNT(*) n FROM users WHERE role='manager'")["n"] <= 1:
            sys.exit("Refusing: that is the last manager.")
        conn.execute("DELETE FROM users WHERE id=?", (row["id"],)); conn.commit()
        dbm.audit(conn, "admin_tools", "user_deleted", a.name); print("User deleted."); return 0


if __name__ == "__main__":
    sys.exit(main())
