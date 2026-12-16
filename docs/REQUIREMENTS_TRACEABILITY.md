# Requirement checklist & traceability (ML-05 SRS) – all items built and tested

| ID | Requirement | Implementation | Module | Test evidence | Status |
|---|---|---|---|---|---|
| FR-01 | prepared = sold + leftover | `validate_records` rejects mismatches; DB ledger per item; other_disposal allowed if documented | data_pipeline.py, /inventory ledger | test_fr01_*, test_other_disposal | Done |
| FR-02 | Seasonal/rolling baseline + candidate model | seasonal-naive & rolling-7 baselines; RF; GB; chronological split | ml.py | test_model_trained_saved_and_compared, test_no_future_leakage | Done |
| FR-03 | Safe quantity rules + censoring | critical-ratio quantile with 95th-pct/capacity caps; censoring rule + Tobit-style estimate | optimizer.py, ml.py | AT-01 tests, test_critical_ratio_logic | Done |
| FR-04 | Waste & lost-sales under 3 policies | `simulate_policies` P1/P2/P3 on holdout | optimizer.py, /optimizer | test_AT03_policy_simulation | Done |
| FR-05 | Per-item uncertainty + manager override | 80 % interval per item; override with reason & cost impact stored | ml.py, /optimizer | test_manager_override_recorded | Done |
| NFR-01 | No cost-cutting that ignores safety/stock-life | 95th-pct cap, capacity cap, shelf-life field, no safety judgement | optimizer.py | test_recommendation_..._capacity | Done |
| NFR-02 | Savings declare costs, assumptions, horizon | `assumptions` + horizon shown with every policy result | optimizer.py | test_AT03_policy_simulation | Done |
| NFR-03 | Manual correction of closure days | event_calendar closed flag; closed days excluded from training and entry | /demand calendar | test_closed_day_blocks_... | Done |
| AT-01 | Best seller sells out early | censored flag + estimate ≥ sales; metrics on uncensored rows | ml.py | test_AT01_* ; docs/ACCEPTANCE_EVIDENCE.md | Done |
| AT-02 | Event cancelled | event feature drives forecast and prep | ml.py, optimizer.py | test_AT02_* | Done |
| AT-03 | Mentor changes penalty | settings/optimizer/scenario multiplier; trade-off shown | optimizer.py | test_AT03_* | Done |
| T1 | Definition & traceability | this file + README | docs | – | Done (draft; add team IDs) |
| T2 | Data acquisition, raw kept | raw CSV kept; imports never overwrite; source manifest | data/ | test_import_* | Done |
| T3 | EDA & validity | Historical Analytics page, legacy `validate_and_analyze.py`, docs/DATA_ASSUMPTIONS.md | analytics.py | – | Done |
| T4 | Baseline + ML, logged settings | `models/experiment_log.jsonl`, seed 42 | ml.py | test_model_trained... | Done |
| T5 | Verification, errors by subset | breakdown by item/slot/weekend/exam/event/weather + worst 3 | /insights, /model | – | Done |
| T6 | Prototype UI | 13-page Flask UI, graceful errors, saved model version | app.py | test_every_page_loads | Done |
| T7 | Review-ready evidence | journal, README, final report draft, AI disclosure | docs/ | – | **Student to finish** (screenshots, demo video, team IDs) |
| CP-1..5 | Mentor checkpoints | ledger + censored days; calendar; baseline & intervals; penalty settings; live perishability/penalty fields | pages | – | Ready to demo |

**Not produced (must be done by the student):** SRS.pdf (the mentor's file), final_report.pdf (draft text in `docs/FINAL_REPORT_DRAFT.md`), screenshots, the 3–5 min demo video, genuine spot counts (2 days) and a 4-week real log, mentor-assigned variant.


**v2 changes:** consistent waste cost (optimizer Co everywhere), Recommendation History page, alert Resolve, optional stock deduction on demand entry, instant demand estimates for new rows (`ml.fill_estimates`), inventory error codes, per-page help text, sidebar synthetic tag. Tests: 108 passing (`docs/test_log_full.txt`).

**v3 change:** login with manager/viewer roles, first-run setup, lockout, CSRF, Users page (`tests/test_auth.py`, 14 tests). Total 122 passing (`docs/test_log_full.txt`).

**v4 change:** Activity Log, optional email password reset, `admin_tools.py` (reset/backup/restore), backup download, safer `setup_project.py --reset`, production server (`serve.py`, `wsgi.py`), HTTPS mode. Tests: `tests/test_hardening.py` (15). Total 137 passing (`docs/test_log_full.txt`).

**v5 change:** invite-code sign-up (`tests/test_signup.py`, 9 tests). Total 147 passing (`docs/test_log_full.txt`).
