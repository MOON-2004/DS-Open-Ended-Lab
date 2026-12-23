"""Direct Python predictions for the same rows used in the two browser demos."""
from pathlib import Path
import joblib
import pandas as pd

bundle = joblib.load(Path(__file__).resolve().parent / 'model' / 'models.joblib')
for case in bundle['demo_cases']:
    row = pd.DataFrame([case['inputs']], columns=bundle['features'])
    estimate = float(bundle['regression'].predict(row)[0])
    alert = int(bundle['classifier'].predict(row)[0])
    print(f"\n{case['name']}: {case['inputs']}")
    print(f"Actual rentals: {case['actual_rentals']} | Raw estimate: {estimate!r} | Raw class: {alert}")
    assert estimate == case['estimate'] and alert == case['alert']
print('\nBoth direct predictions match the saved reference outputs.')
