# CanteenIQ – Smart Canteen Food Waste Planner (ML-05)

AI-assisted demand forecasting and preparation planning for a campus canteen.
**Problem (SRS ML-05):** *How much of each menu item should a campus canteen prepare to reduce waste without causing frequent stock-outs?*

> **Data honesty.** A small "SYNTHETIC DEMO DATA" tag stays in the sidebar of every page; the Model Performance page and all reports carry a full notice.
>
> **Data honesty (details).** All 7,200 demonstration records are **SYNTHETIC** (`data_origin='synthetic'`). They are *not* real canteen observations. Model accuracy reported here describes how well the model recovers patterns **we ourselves simulated**; it says nothing about real-world accuracy. Genuine observations are imported separately (`data_origin='observed'`) and kept apart. See `docs/DATA_ASSUMPTIONS.md`.

## 1. Quick start (Windows PowerShell)
```powershell
cd CanteenIQ
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
python generate_data.py               # (optional) rebuild synthetic CSV; a ready CSV is already in data/synthetic
python setup_project.py --reset       # creates SQLite DB, loads data, trains + saves the model (~40 s)
python run.py                         # open http://127.0.0.1:5000
python -m pytest tests -q             # 147 automated tests
python acceptance_evidence.py         # regenerates docs/ACCEPTANCE_EVIDENCE.md (AT-01..AT-03)
```
Retrain later (after importing real data): `python train_model.py` **or** Settings → *Retrain model*. The model never retrains on a page refresh.
Optional: set a secret key before running (`$env:CANTEENIQ_SECRET_KEY="your-long-random-text"`). 
Pages need internet once for the Bootstrap / Chart.js CDN files.

### Login and roles
* **First visit:** the app shows a *First-time setup* page where you create the **manager** account (min 8-character password). No default password exists.
* **Or via environment variables** (handy on a host), before starting: `CANTEENIQ_ADMIN_USER`, `CANTEENIQ_ADMIN_PASSWORD` (optional viewer: `CANTEENIQ_VIEWER_USER`, `CANTEENIQ_VIEWER_PASSWORD`). Used only when no users exist yet.
* **Roles:** *manager* can change anything and manage users (Users page); *viewer* is read-only but can run forecasts, simulations and recommendations (not save overrides).
* **Protections:** passwords stored only as salted hashes; 5 wrong passwords lock the account for 5 minutes; CSRF token on every change; HttpOnly + SameSite cookies; 8-hour sessions; security headers; open-redirect check. Set `CANTEENIQ_HTTPS=1` when served over HTTPS. Secret key: `CANTEENIQ_SECRET_KEY`, otherwise a random key is created once in `instance/secret.key` (keep that file private).
* **Self sign-up by invite code:** there is no open registration. A manager generates a code on the **Users** page (valid 1/7/30 days, 1–100 uses), shares it with the page `/signup`, and the new person creates a **viewer** account. Codes are shown once and stored only as hashes; managers can revoke them; 10 wrong codes from one address in 10 minutes blocks further tries; a failed form (e.g. weak password) does not use up the code. Only a manager can create manager accounts.
* **Activity Log (managers):** every sign-in, failed attempt, lockout, denied action and change is recorded with user, time and IP – never passwords or record contents. Searchable, CSV download, auto-deleted after 1 year.
* **Forgotten password:** (1) a manager resets it on the Users page; (2) on the server run `python admin_tools.py reset NAME` (works even if nobody can sign in); (3) optional **email link** on the login page – needs an email on the account and SMTP settings: `CANTEENIQ_SMTP_HOST`, `CANTEENIQ_SMTP_PORT`, `CANTEENIQ_SMTP_USER`, `CANTEENIQ_SMTP_PASSWORD`, `CANTEENIQ_SMTP_FROM`, and `CANTEENIQ_BASE_URL` (your public address). Links work once, expire in 30 minutes, max 3 per hour; the page never reveals whether an account exists.
* **Backups:** Settings → *Download backup* (managers), or `python admin_tools.py backup`; restore with `python admin_tools.py restore FILE` while the app is stopped (a safety copy is made). `setup_project.py --reset` now **refuses** to delete users or genuine records unless you add `--force`, and always keeps a `before_reset_*.db` copy.
* **Production serving:** `python serve.py` (waitress; `HOST`, `PORT` variables) or `gunicorn wsgi:app`. Set `CANTEENIQ_DB_PATH` / `CANTEENIQ_MODEL_DIR` to a persistent disk, `CANTEENIQ_HTTPS=1` (redirects to HTTPS, HSTS, secure cookies) and `CANTEENIQ_BEHIND_PROXY=1` when a host terminates HTTPS for you, and `CANTEENIQ_SECRET_KEY` for the session key.
* **Still NOT covered (be honest in your report):** HTTPS itself must be provided by the host/certificate; no two-factor login; no Content-Security-Policy header (pages use inline scripts and CDN files); the audit log lives in the same database as the data (a user with server access could alter it); SMTP reset emails were tested with a mock sender, not a real mail server.

## 2. What is in the folder
| Path | Purpose |
|---|---|
| `generate_data.py` | Improved synthetic generator (hidden true demand, realistic manager habit, closures, one surprise day). Original kept in `legacy/`. |
| `canteeniq/db.py` | SQLite schema (11 tables, keys, CHECK constraints) + seeding |
| `canteeniq/data_pipeline.py` | Validation (FR-01), import, censoring rule (FR-03), leakage-safe features, chronological split |
| `canteeniq/ml.py` | Training, comparison, evaluation, Joblib saving, `Forecaster` (loads saved model) |
| `canteeniq/optimizer.py` | Newsvendor/critical-ratio optimiser, 3-policy simulation (FR-04), scenarios |
| `canteeniq/analytics.py` | Analytics, waste intelligence, alerts, dashboard figures |
| `canteeniq/reports.py` | 7 reports → CSV / Excel / PDF |
| `canteeniq/app.py` + `templates/` + `static/` | Flask routes/API and the 13-page UI |
| `train_model.py`, `setup_project.py`, `run.py` | Command-line entry points |
| `tests/` | pytest suite (147 tests) |
| `models/` | `canteeniq_model.joblib`, `model_metadata.json`, `experiment_log.jsonl`, `archive/` |
| `docs/` | Traceability, data assumptions, experiment journal, final-report draft, acceptance evidence, test log |

## 3. Architecture
Browser (Bootstrap 5 + Chart.js) → Flask JSON API (`app.py`) → modules (`data_pipeline`, `ml`, `optimizer`, `analytics`, `reports`) → SQLite (`instance/canteeniq.db`) and Joblib model bundle (`models/`).

## 4. Machine-learning method (plain language)
1. **Validate** every record: `prepared = sold + leftover (+ documented other disposal)` (FR-01); dates, slots, negatives, duplicates, outliers.
2. **Censoring (FR-03).** When an item sells out, sales are only a *lower bound* of demand. A record is *censored* if `stockout_flag=1` or (`leftover=0` and `sold>0`). We (a) fit a quick model on uncensored training rows, (b) replace each censored target by the expected demand given demand ≥ sales (Tobit-style), (c) compute accuracy only on uncensored rows.
3. **Features** (past-only, no leakage – tested): item, meal slot, weekday, month, day of month, weekend, event, exam, weather, lag-1/7/14, rolling 7/28-day mean, seasonal-naive 4-week mean, item historical mean.
4. **Chronological split by date:** train 70 % → validation 15 % → test 15 %.
5. **Models:** seasonal-naive baseline, rolling-7 baseline, Random Forest, Gradient Boosting. Selected on **validation WAPE**; ML models are re-fit on train+val before the test check; the deployed model is re-fit on all data.
6. **Uncertainty (FR-05):** validation residual ratios per item give an 80 % interval (widened by a stated heuristic for horizons > 1 day).
7. **Explainability:** permutation importance + "what-if" effects of event/exam/weather. *Importance is not causation.*

### Results (this run; synthetic data; metrics on uncensored rows)
| Model | Val MAE | Val RMSE | Val WAPE % | Test MAE | Test RMSE | Test WAPE % |
|---|---|---|---|---|---|---|
| Seasonal-naive baseline | 3.05 | 5.12 | 10.62 | 3.48 | 5.74 | 12.05 |
| Rolling 7-day mean | 6.59 | 10.76 | 22.93 | 5.88 | 9.70 | 20.40 |
| **Random Forest (selected)** | 2.80 | 4.63 | **9.75** | 3.52 | 5.67 | 12.21 |
| Gradient Boosting | 2.87 | 4.61 | 9.98 | 3.52 | 5.54 | 12.22 |

**Honest reading:** the ML models beat the baseline on validation but **not on the test period** (12.21 % vs 12.05 %). On this synthetic data the seasonal-naive baseline is already very strong because the data were generated from smooth weekday/seasonal rules. We do not claim the ML model is better on test.

## 5. Preparation optimiser (transparent maths)
`Co` = cost of an unsold unit (the Waste Analytics, dashboard and reports use this same Co, so all waste costs match) = prep_cost × (0.5 + 0.5·min(1, perishability/0.30)); `Cu` = lost margin + shortage penalty; critical ratio `CR = Cu/(Cu+Co)`; target = CR-quantile of the demand distribution, capped at the 95th percentile (shelf-life safety, NFR-01) and at capacity; prepare = target − stock in hand. Policy comparison on the holdout (FR-04): P1 *repeat last week*, P2 *forecast mean*, P3 *cost-optimal*. In this run P3 had the best fill rate and was clearly cheapest when the shortage penalty was ×4 (Rs 56,371 vs Rs 69,541 for P2); at ×1 P2 and P3 were nearly equal (Rs 43,029 vs 43,442). Savings are expected values over the stated 54-day holdout horizon on synthetic data (NFR-02).

## 6. Modules (16 sidebar pages)
Dashboard (alerts can be resolved) · Food Items · Inventory (+reconciliation, reconciled item ledger, censored days) · Demand Records (entry with optional stock deduction, CSV/Excel import with validation, closure/event/exam calendar; new sold-out days get a demand estimate immediately, no retrain needed) · Demand Forecast · Historical Analytics · Waste Analytics · Preparation Optimizer (+manager override, 3-policy table) · Recommendation History (all recommendations + overrides, CSV) · Scenario Simulator (marked SIMULATED) · AI Insights (importance, error by subset, alerts with reasons) · Model Performance · Reports · Settings (cost assumptions, retrain, backup) · Users (incl. invite codes) and Activity Log (managers only).

## 7. User guide (short)
1. Open *Settings* → check data origin table; use *Retrain* after new imports.
2. *Food Items*: set price, prep cost, capacity, perishability, penalty.
3. *Inventory*: record opening stock/receipts/consumption; reconcile with a physical count.
4. *Demand Records*: enter a day or import a file (tick *Validate only* first). Mark closed days in the calendar (NFR-03).
5. *Demand Forecast* → *Preparation Optimizer* for tomorrow's plan; use the override box if you know better and give a reason.
6. *Scenario Simulator* for what-ifs; *Reports* for exports.

## 8. Limitations
* Training data are synthetic; real accuracy is unknown until ≥ 4 weeks of genuine logs (`data/observed/`) are imported and the model is retrained.
* Censored demand is *estimated*, not observed; estimates for sold-out rows remain biased low (e.g. true 162 vs estimate 114 on one Tea day).
* 80 % intervals covered the true synthetic demand 76.9 % of the time on the holdout (slightly narrow).
* Forecast horizon limited to 30 days; multi-day forecasts are recursive and less certain.
* Cost model is simple (single recovery factor, no ingredient-level planning, no salvage beyond it). **No food-safety judgement is made;** managers must respect shelf life themselves.
* Weather for future dates is a manual input (default Sunny); no weather API.
* UI was verified through automated route/JS-syntax tests, not by visual inspection in a browser – please open each page once and check.

## 9. Future work
Real weather/timetable feeds, quantile regression models, ingredient-level inventory, user logins, scheduled retraining, mobile data entry.

## 10. AI-usage disclosure & attribution
This project was built with assistance from Claude (Anthropic). The student must be able to explain and reproduce all code (SRS §14). Methods referenced: Newsvendor model; Random Forests (Breiman 2001); Gradient Boosting (Friedman 2001); Tobit censoring (Tobin 1958). Libraries: Flask, pandas, scikit-learn, Bootstrap, Chart.js (see `data/SOURCE_MANIFEST.md`).
