import os
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent

class Config:
    # CANTEENIQ_DB_PATH / CANTEENIQ_MODEL_DIR let a host point both at a persistent disk
    DB_PATH = Path(os.environ.get("CANTEENIQ_DB_PATH", BASE_DIR / "instance" / "canteeniq.db"))
    MODEL_DIR = Path(os.environ.get("CANTEENIQ_MODEL_DIR", BASE_DIR / "models"))
    SYNTH_CSV = BASE_DIR / "data" / "synthetic" / "canteen_history_12_months.csv"
    SYNTH_CAL = BASE_DIR / "data" / "synthetic" / "event_calendar_synthetic.csv"
    SECRET_KEY = os.environ.get("CANTEENIQ_SECRET_KEY", "dev-only-change-me")
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024

MEAL_SLOTS = ["Breakfast", "Lunch"]
WEATHER = ["Sunny", "Cloudy", "Rainy"]
DEFAULT_SETTINGS = {
    "shortage_penalty_multiplier": "1.0",   # scales each item's goodwill penalty (AT-03)
    "waste_alert_pct": "20",                # waste % above which an alert is raised
    "include_synthetic_in_training": "1",   # 0 = train on genuine/observed data only
    "min_training_days": "28",              # PDF: at least 4 weeks of data
    "forecast_horizon_limit_days": "30",
}
