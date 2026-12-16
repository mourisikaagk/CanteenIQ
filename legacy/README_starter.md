# CanteenIQ – 12-Month Data Starter

This is an updated starter foundation, not the complete CanteenIQ application.

## What's included
- 12 months of clearly labelled synthetic demonstration records
- 10 sample food items and 2 meal slots per day
- Data validation and exploratory analysis charts
- A blank template for entering genuine observed spot counts

## Windows PowerShell setup
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python generate_data.py
python validate_and_analyze.py
```
If activation is blocked, run `.venv\Scripts\python.exe` instead of `python`.

## Data integrity
Generated records are synthetic and must never be represented as actual canteen observations. Synthetic data is useful for developing and testing the pipeline, but does not establish real-world model accuracy. Add genuine observations only after collecting them.

## Next development stages
1. Inspect the internship assignment PDF and map every requirement.
2. Build the Flask application and SQLite database.
3. Add baseline and machine-learning forecasting with chronological evaluation.
4. Add waste analytics, preparation optimization, alerts, scenario analysis, reports and tests.
