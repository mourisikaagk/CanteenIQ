# Acceptance-test evidence (generated 2026-12-14 10:40)

Model: **Random Forest Regressor** `v20261214-104036` · data includes synthetic records: **True** · split: train ['2025-12-14', '2026-08-23'], validation ['2026-08-24', '2026-10-18'], test ['2026-10-19', '2026-12-12']

## AT-01 – A best-selling item sells out early

Censored (sold-out) records: **2483 of 7200 (34.5%)**. Rule: stockout_flag=1 OR (leftover=0 AND sold>0).

Largest sold-out records (sales are only a LOWER BOUND of demand):

| item   | service_date   | meal_slot   |   prepared |   sold |   demand_estimate |   true_demand_SYNTHETIC_ONLY |
|:-------|:---------------|:------------|-----------:|-------:|------------------:|-----------------------------:|
| Tea    | 2026-10-15     | Breakfast   |        114 |    114 |             117.6 |                          117 |
| Tea    | 2026-10-20     | Breakfast   |        114 |    114 |             117.6 |                          130 |
| Tea    | 2026-10-05     | Breakfast   |        111 |    111 |             114.1 |                          119 |
| Tea    | 2026-10-22     | Breakfast   |        109 |    109 |             114.1 |                          162 |
| Tea    | 2026-10-12     | Breakfast   |        106 |    106 |             111.9 |                          138 |
| Tea    | 2026-10-09     | Breakfast   |        104 |    104 |             107.1 |                          105 |

On the holdout period, sold-out rows: error of using *sales as demand* = **4.32 units** vs censoring-aware estimate = **3.15 units** (synthetic data only: true demand is known).

**Result:** the model never treats observed sales as unconstrained demand on sold-out records; training targets on those rows are Tobit-style estimates >= sales, and accuracy metrics are computed only on uncensored rows.

## AT-02 – A planned event is cancelled

| item   | date       | slot      |   forecast_with_event |   forecast_event_cancelled |   prep_with_event |   prep_event_cancelled |
|:-------|:-----------|:----------|----------------------:|---------------------------:|------------------:|-----------------------:|
| Tea    | 2026-12-24 | Breakfast |                  93.1 |                       87.7 |               107 |                    101 |
| Dosa   | 2026-12-24 | Breakfast |                  73.5 |                       64.5 |                80 |                     70 |
| Meals  | 2026-12-24 | Lunch     |                  84.1 |                       74.2 |                89 |                     79 |

**Result:** cancelling the event lowers both the forecast and the recommended preparation.

## AT-03 – Mentor changes the shortage penalty

Item Dosa / Breakfast / 2026-12-24, forecast 73.5.

|   penalty_multiplier |   critical_ratio |   recommended_prep |   expected_excess |   expected_shortage |   expected_cost_Rs |   service_level_% |
|---------------------:|-----------------:|-------------------:|------------------:|--------------------:|-------------------:|------------------:|
|                  0   |            0.556 |                 79 |              5.22 |                2.35 |              61.02 |              57.3 |
|                  0.5 |            0.608 |                 80 |              5.82 |                1.95 |              66.25 |              65.5 |
|                  1   |            0.649 |                 80 |              5.82 |                1.95 |              70.65 |              65.5 |
|                  2   |            0.71  |                 81 |              6.51 |                1.64 |              78.95 |              71.8 |
|                  4   |            0.785 |                 83 |              8.01 |                1.14 |              91.07 |              78.2 |
|                  8   |            0.858 |                 86 |             10.49 |                0.62 |             106.53 |              84.5 |


### Policy simulation on the holdout period (FR-04)


Shortage penalty x1.0 · horizon 54 service days (2026-10-19 to 2026-12-12) · demand basis: hidden synthetic true demand (data are synthetic)

| policy                        |   waste_cost |   lost_sales_cost |   total_cost |   fill_rate_pct |   stockout_rate_pct |   saving_vs_P1 |
|:------------------------------|-------------:|------------------:|-------------:|----------------:|--------------------:|---------------:|
| P1 Repeat last week           |      38263.1 |           20339.1 |      58602.2 |           95.61 |               22.31 |            0   |
| P2 Forecast mean              |      17240.2 |           25789.1 |      43029.3 |           94.61 |               31.57 |        15572.8 |
| P3 Cost-optimal (CR quantile) |      30730.7 |           12710.8 |      43441.5 |           97.57 |               16.48 |        15160.7 |


Shortage penalty x4.0 · horizon 54 service days (2026-10-19 to 2026-12-12) · demand basis: hidden synthetic true demand (data are synthetic)

| policy                        |   waste_cost |   lost_sales_cost |   total_cost |   fill_rate_pct |   stockout_rate_pct |   saving_vs_P1 |
|:------------------------------|-------------:|------------------:|-------------:|----------------:|--------------------:|---------------:|
| P1 Repeat last week           |      38263.1 |           41152.3 |      79415.4 |           95.61 |               22.31 |           0    |
| P2 Forecast mean              |      17240.2 |           52300.9 |      69541.1 |           94.61 |               31.57 |        9874.34 |
| P3 Cost-optimal (CR quantile) |      40759.6 |           15611.3 |      56371   |           98.43 |               10.93 |       23044.5  |


_Assumptions (NFR-02): Costs per unit: Co = prep_cost x recovery factor (perishability-based); Cu = lost margin + shortage penalty. Demand uncertainty = forecast x empirical validation residual ratios. Salvage/carry-over beyond the recovery factor is ignored. Stock is assumed usable at this service and within its shelf life (manager responsibility; no food-safety judgement is made). Savings are expected values over the stated horizon, not guarantees. Horizon: 54 service days of the holdout period; all 20 item/slot series._
