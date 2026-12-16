"""Improved SYNTHETIC data generator for CanteenIQ (replaces the original starter generator,
which is preserved in legacy/generate_data_original.py).

WHAT CHANGED AND WHY (all assumptions are documented in docs/DATA_ASSUMPTIONS.md):
 1. The manager's preparation is NOT derived from true demand any more (that would be unrealistic).
    Preparation follows a human habit: the average of the last 4 same-weekday sales x a random 0.92-1.18 factor.
    This creates natural leftovers AND natural stock-outs.
 2. The hidden "true demand" is saved in `true_demand_synthetic` so we can check how well the project
    handles stock-out censoring.  It is used ONLY for evaluation, never as a model feature.
 3. Items have meal-slot affinity (idli = breakfast item, biryani = lunch item).
 4. Rain helps tea/samosa and hurts the rest.  Weekday-specific factors, a shared daily 'mood' shock.
 5. Closed days (public holidays) are generated with NO records and are listed in the event calendar.
 6. One unplanned 'surprising demand day' is injected (requirement: document one surprising day).
 7. Real cost matrix: prep_cost is ~45-60% of price (the old file multiplied price by perishability).
Every row has data_origin = 'synthetic'.  NOTHING here is real canteen data.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("data/synthetic/canteen_history_12_months.csv")
CAL_OUT = Path("data/synthetic/event_calendar_synthetic.csv")

# item: (base demand, price Rs, cost ratio, perishability 0-1, capacity, breakfast affinity, lunch affinity, rain effect)
ITEMS = {
    "Idli":        (70, 12, 0.45, 0.18, 180, 1.00, 0.20, 0.92),
    "Dosa":        (85, 18, 0.48, 0.22, 160, 1.00, 0.35, 0.93),
    "Pongal":      (55, 15, 0.50, 0.20, 120, 1.00, 0.10, 0.95),
    "Poori":       (65, 17, 0.52, 0.24, 130, 0.90, 0.25, 0.94),
    "Meals":       (95, 38, 0.55, 0.16, 200, 0.05, 1.00, 0.97),
    "Lemon Rice":  (60, 22, 0.50, 0.18, 140, 0.15, 1.00, 0.95),
    "Curd Rice":   (50, 20, 0.48, 0.14, 120, 0.10, 1.00, 0.85),
    "Veg Biryani": (90, 42, 0.58, 0.20, 180, 0.05, 1.00, 0.96),
    "Samosa":      (45, 10, 0.55, 0.30, 100, 0.80, 0.60, 1.12),
    "Tea":         (110, 5, 0.40, 0.08, 250, 1.00, 0.55, 1.15),
}
WEEKDAY = [1.00, 1.02, 1.03, 1.00, 0.95, 0.68, 0.45]       # Mon..Sun
CLOSED_MD = [(1, 26), (8, 15), (10, 2), (12, 25), (11, 1)]   # fixed-date holidays (synthetic)


def price_band(p):
    return "Low" if p <= 15 else ("Mid" if p <= 30 else "High")


def generate(end_date=None, days=365, seed=42):
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end_date) if end_date else pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    dates = pd.date_range(end=end, periods=days, freq="D")
    surprise_day = dates[int(days * 0.55)]
    rows, cal, hist = [], [], {}
    mood = 0.0
    for i, date in enumerate(dates):
        closed = int((date.month, date.day) in CLOSED_MD)
        exam = int(date.month in [3, 4, 9, 10] and 5 <= date.day <= 22)
        event = int(date.day in (10, 24))   # campus events: 10th and 24th of each month (synthetic calendar)
        note = "Synthetic holiday closure" if closed else ""
        if date == surprise_day:
            note = "SYNTHETIC SURPRISE DAY: unplanned demand spike (e.g. unannounced visitors)"
        cal.append({"date": date.date().isoformat(), "event_flag": event, "exam_flag": exam,
                    "closed": closed, "note": note, "data_origin": "synthetic"})
        mood = 0.6 * mood + rng.normal(0, 0.06)          # shared day-level shock (AR(1))
        weather = rng.choice(["Sunny", "Cloudy", "Rainy"], p=[0.55, 0.30, 0.15])
        if closed:
            continue
        season = 1.0 + 0.10 * np.sin(2 * np.pi * (date.month - 1) / 12)
        trend = 1.0 + 0.0002 * i
        for item, (base, price, cr, per, cap, aff_b, aff_l, rain) in ITEMS.items():
            for slot, aff in (("Breakfast", aff_b), ("Lunch", aff_l)):
                ex = (1.20 if item in ("Tea", "Samosa") else 1.06) if exam else 1.0
                ev = 1.25 if event else 1.0
                wf = rain if weather == "Rainy" else 1.0
                sp = 2.3 if (date == surprise_day and item in ("Tea", "Samosa", "Dosa", "Meals")) else 1.0
                exp = base * aff * 0.8 * WEEKDAY[date.dayofweek] * season * trend * ex * ev * wf * sp * np.exp(mood)
                demand = int(min(max(0, round(exp * rng.normal(1.0, 0.10))), cap * 1.5))
                key = (item, slot)
                past = [s for (d, s) in hist.get(key, []) if d.dayofweek == date.dayofweek][-4:]
                habit = np.mean(past) if past else exp
                prepared = int(min(cap, max(5, round(habit * rng.uniform(0.95, 1.20)))))
                sold = min(demand, prepared)
                # manager habit: after a sell-out he remembers 'I ran out' and adds ~15% next time
                hist.setdefault(key, []).append((date, sold * 1.15 if demand > prepared else sold))
                rows.append({
                    "date": date.date().isoformat(), "item": item, "meal_slot": slot,
                    "prepared": prepared, "sold": sold, "leftover": prepared - sold, "other_disposal": 0,
                    "price": price, "prep_cost": round(price * cr, 2), "perishability_score": per,
                    "capacity": cap, "price_band": price_band(price),
                    "day_type": "Weekend" if date.dayofweek >= 5 else "Weekday",
                    "exam_flag": exam, "event_flag": event, "weather": weather,
                    "stockout_flag": int(demand > prepared),
                    "true_demand_synthetic": demand,          # hidden truth: evaluation ONLY
                    "data_origin": "synthetic"})
    # planned calendar for the NEXT 60 days (synthetic assumption: same rules) so forecasts can use event/exam/closure flags
    for date in pd.date_range(end + pd.Timedelta(days=1), periods=60, freq="D"):
        closed = int((date.month, date.day) in CLOSED_MD)
        cal.append({"date": date.date().isoformat(),
                    "event_flag": int(date.day in (10, 24)), "exam_flag": int(date.month in [3, 4, 9, 10] and 5 <= date.day <= 22),
                    "closed": closed, "note": "Synthetic PLANNED calendar entry", "data_origin": "synthetic"})
    return pd.DataFrame(rows), pd.DataFrame(cal)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-date", default=None, help="YYYY-MM-DD (default: yesterday)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    df, cal = generate(a.end_date, seed=a.seed)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False); cal.to_csv(CAL_OUT, index=False)
    print(f"Created {len(df):,} SYNTHETIC records: {OUT}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}  | closed days: {int(cal['closed'].sum())}")
    print(f"Stock-out (censored) rows: {df['stockout_flag'].mean():.1%}")
    print("Reminder: synthetic demonstration data, NOT real canteen observations.")
