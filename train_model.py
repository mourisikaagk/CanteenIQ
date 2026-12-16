"""Train + evaluate the forecasting models and save the best one (run once, or again after importing new data).
    python train_model.py
Never runs automatically on a page refresh."""
import json, sys
from canteeniq import db, ml
from canteeniq.config import Config

if __name__ == "__main__":
    conn = db.init_db(Config.DB_PATH)
    meta = ml.train_and_evaluate(conn, Config.MODEL_DIR, log_note=" ".join(sys.argv[1:]) or "cli training run")
    print(f"\nSelected model (best validation WAPE): {meta['model_name']}   version {meta['model_version']}")
    print(f"Split: {json.dumps(meta['split'])}")
    print(f"{'Model':58s} {'split':11s} {'MAE':>7s} {'RMSE':>7s} {'WAPE%':>7s}")
    for n, v in meta["comparison"].items():
        for s in ("validation", "test"):
            m = v[s]; print(f"{n:58s} {s:11s} {m['MAE']:7.2f} {m['RMSE']:7.2f} {m['WAPE']:7.2f}")
    print("\nNote:", meta["note"], "-", meta["metric_scope"])
    print("Synthetic diagnostics:", json.dumps(meta["synthetic_diagnostics"]))
