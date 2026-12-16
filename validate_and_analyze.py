from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA = Path("data/synthetic/canteen_history_12_months.csv")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
required = ["date", "item", "meal_slot", "prepared", "sold", "leftover", "data_origin"]
missing = sorted(set(required) - set(df.columns))
if missing:
    raise ValueError(f"Missing required columns: {missing}")
if df.duplicated(["date", "item", "meal_slot"]).any():
    raise ValueError("Duplicate date/item/meal_slot records found.")
for col in ["prepared", "sold", "leftover"]:
    if (df[col] < 0).any():
        raise ValueError(f"Negative values found in {col}.")
if (df["sold"] > df["prepared"]).any():
    raise ValueError("Sales exceed preparation; inspect stock-out/data definitions.")
if not (df["prepared"] == df["sold"] + df["leftover"]).all():
    raise ValueError("Reconciliation failed: prepared must equal sold + leftover.")
if not (df["data_origin"] == "synthetic").all():
    raise ValueError("Unexpected data origin in synthetic dataset.")

daily = df.groupby("date", as_index=False)[["prepared", "sold", "leftover"]].sum()
plt.figure(figsize=(12, 5))
plt.plot(daily["date"], daily["sold"], label="Sold")
plt.title("Daily Recorded Sales – Synthetic Demonstration Data")
plt.xlabel("Date"); plt.ylabel("Quantity"); plt.legend(); plt.tight_layout()
plt.savefig(OUT / "daily_sales_trend.png", dpi=150); plt.close()

pop = df.groupby("item")["sold"].sum().sort_values(ascending=False)
plt.figure(figsize=(10, 5))
pop.plot(kind="bar")
plt.title("Item Popularity – Synthetic Demonstration Data")
plt.xlabel("Food item"); plt.ylabel("Total sold"); plt.tight_layout()
plt.savefig(OUT / "item_popularity.png", dpi=150); plt.close()

plt.figure(figsize=(8, 5))
daily[["prepared", "sold", "leftover"]].sum().plot(kind="bar")
plt.title("Overall Preparation, Sales and Leftovers – Synthetic Data")
plt.ylabel("Quantity"); plt.tight_layout()
plt.savefig(OUT / "prepared_sold_leftover.png", dpi=150); plt.close()

summary = {
    "rows": len(df),
    "start_date": df["date"].min(),
    "end_date": df["date"].max(),
    "items": df["item"].nunique(),
    "synthetic_only": bool((df["data_origin"] == "synthetic").all())
}
pd.Series(summary).to_csv(OUT / "validation_summary.csv", header=["value"])
print("Validation passed.")
print(summary)
print(f"Charts and summary saved in: {OUT.resolve()}")
