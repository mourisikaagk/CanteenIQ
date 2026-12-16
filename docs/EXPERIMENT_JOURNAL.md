# Experiment journal
| Step | What was done | Outcome |
|---|---|---|
| 1 | Inspected starter ZIP: generator made prepared = demand × U(0.9,1.1) (unrealistic, no hidden demand), prep_cost = price × perishability (illogical), only 8 events/yr | Rewrote generator (kept original in `legacy/`) |
| 2 | First generator run: 44.8 % stock-outs (manager habit ratcheted down on censored sales) | Added +15 % after sell-out and wider factor → 23 % |
| 3 | Too few event days for the model to learn an event effect (8) | Events on 10th/24th every month; effect ×1.25 |
| 4 | Trained baselines, RF, GB (seed 42). Validation WAPE: baseline 10.62, RF 9.75, GB 9.98 | RF selected on validation |
| 5 | Test WAPE: baseline 12.05, RF 12.21, GB 12.22 | Reported honestly: no test advantage for ML |
| 6 | Censoring-aware targets: error on sold-out holdout rows 4.32 → 3.15 units vs treating sales as demand | Kept |
| 7 | Tests found two bugs (missing `other_disposal` column crash; first-day rows lacked `demand_estimate`) | Fixed; 93/93 tests pass |
| 8 | Policy simulation: P3 wins when shortage penalty is high; ≈ P2 at ×1 | Documented, defend penalty choice at CP-4 |
Full machine log of every training run: `models/experiment_log.jsonl`.
