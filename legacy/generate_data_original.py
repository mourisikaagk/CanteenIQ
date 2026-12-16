from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("data/synthetic/canteen_history_12_months.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
items = {
    "Idli": (70, 12, 0.18, 180),
    "Dosa": (85, 18, 0.22, 160),
    "Pongal": (55, 15, 0.20, 120),
    "Poori": (65, 17, 0.24, 130),
    "Meals": (95, 38, 0.16, 200),
    "Lemon Rice": (60, 22, 0.18, 140),
    "Curd Rice": (50, 20, 0.14, 120),
    "Veg Biryani": (90, 42, 0.20, 180),
    "Samosa": (45, 10, 0.30, 100),
    "Tea": (110, 5, 0.08, 250),
}
dates = pd.date_range(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1),
                      periods=365, freq="D")
rows = []

for day_index, date in enumerate(dates):
    dow = date.dayofweek
    weekend_factor = 0.78 if dow >= 5 else 1.0
    month_factor = 1.0 + 0.12 * np.sin(2 * np.pi * (date.month - 1) / 12)
    exam = int(date.month in [3, 4, 9, 10] and date.day in range(5, 23))
    event = int(date.day in [1, 15] and date.month in [1, 4, 8, 12])
    weather = rng.choice(["Sunny", "Cloudy", "Rainy"], p=[0.55, 0.30, 0.15])

    for item, (base, price, perishability, capacity) in items.items():
        for meal_slot, slot_factor in [("Breakfast", 0.72), ("Lunch", 1.0)]:
            trend = 1.0 + 0.00025 * day_index
            exam_factor = 1.10 if exam else 1.0
            event_factor = 1.18 if event else 1.0
            weather_factor = 0.92 if weather == "Rainy" else 1.0
            noise = rng.normal(1.0, 0.12)
            expected = base * slot_factor * weekend_factor * month_factor * trend * exam_factor * event_factor * weather_factor
            demand = max(0, int(round(expected * noise)))
            demand = min(demand, capacity)
            # Prepare slightly above/below latent demand to create realistic leftovers and stock-outs.
            prepared = max(0, int(round(demand * rng.uniform(0.88, 1.16))))
            prepared = min(prepared, capacity)
            sold = min(demand, prepared)
            stockout = int(demand > prepared)
            leftover = max(0, prepared - sold)
            rows.append({
                "date": date.date().isoformat(),
                "item": item,
                "meal_slot": meal_slot,
                "prepared": prepared,
                "sold": sold,
                "leftover": leftover,
                "price": price,
                "prep_cost": round(price * perishability, 2),
                "perishability_score": perishability,
                "capacity": capacity,
                "day_type": "Weekend" if dow >= 5 else "Weekday",
                "exam_flag": exam,
                "event_flag": event,
                "weather": weather,
                "stockout_flag": stockout,
                "data_origin": "synthetic"
            })

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print(f"Created {len(df):,} synthetic records: {OUT}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print("Reminder: these are synthetic demonstration records, not real canteen observations.")
