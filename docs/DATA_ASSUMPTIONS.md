# Synthetic data assumptions (every assumption of `generate_data.py`)
Source: generated locally with seed 42, 365 days ending 2026-12-12, 10 items × 2 slots; 7,200 rows; 5 closed days. License: self-generated, free to use. **Not real.**
1. Base demand per item; slot affinity (e.g. Idli lunch = 20 % of breakfast level).
2. Weekday factors Mon–Sun: 1.00, 1.02, 1.03, 1.00, 0.95, 0.68, 0.45; seasonal sine ±10 %; slow growth trend 0.02 %/day.
3. Exam days (Mar/Apr/Sep/Oct, days 5–22): ×1.20 tea/samosa, ×1.06 others. Events on the 10th and 24th of each month: ×1.25.
4. Rain: tea/samosa +12–15 %, others −3 to −15 %. Weather probabilities 55/30/15 % (Sunny/Cloudy/Rainy).
5. Shared AR(1) daily mood shock (σ≈0.06) + 10 % item noise.
6. Closed days (no records): 26 Jan, 15 Aug, 2 Oct, 1 Nov, 25 Dec. Future 60-day planned calendar uses the same rules.
7. One **surprise day** (~day 200): ×2.3 for Tea, Samosa, Dosa, Meals, no event flag. Marked in `event_calendar.note`.
8. Manager preparation habit: mean of last 4 same-weekday sales (×1.15 after a sell-out) × U(0.95, 1.20), capped by capacity.
9. Sold = min(demand, prepared); stock-out = demand > prepared (≈ 23 % of rows). True demand kept in `true_demand_synthetic` **for evaluation only, never a feature**.
10. Prep cost = 40–58 % of price; perishability 0.08–0.30.
**Consequence:** patterns are simple and learnable, so forecasting is easier than in reality. Real data will be noisier.
