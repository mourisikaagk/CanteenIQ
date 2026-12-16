"""Production-style server (works on Windows and Linux):  python serve.py
Environment: HOST (default 127.0.0.1; use 0.0.0.0 on a host), PORT (default 5000)."""
import os
from waitress import serve
from wsgi import app

if __name__ == "__main__":
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "5000"))
    print(f"CanteenIQ serving on http://{host}:{port}")
    serve(app, host=host, port=port, threads=6)
