# Data Dictionary

| Field | Meaning |
|---|---|
| date | Calendar date of the record |
| item | Food item |
| meal_slot | Breakfast or Lunch |
| prepared | Quantity prepared |
| sold | Quantity sold in this synthetic simulation |
| leftover | Prepared quantity not sold |
| price | Illustrative selling price |
| prep_cost | Illustrative preparation cost |
| perishability_score | Illustrative perishability indicator |
| capacity | Illustrative maximum preparation capacity |
| day_type | Weekday or Weekend |
| exam_flag | Simulated exam-period indicator |
| event_flag | Simulated event indicator |
| weather | Simulated weather category |
| stockout_flag | Indicates simulated demand may have exceeded preparation |
| data_origin | Must remain `synthetic` for generated records |

All values and patterns are illustrative. The dataset is for software development and demonstration, not evidence of real canteen demand or model accuracy.

## CanteenIQ v2 additions
`other_disposal` (units discarded for documented reasons), `price_band` (Low/Mid/High), `true_demand_synthetic` (hidden truth, evaluation only), `demand_estimate` (censoring-aware target stored in DB), `censored` (derived: stockout_flag=1 or leftover=0 & sold>0). See `canteeniq/db.py` for the full SQLite schema.
