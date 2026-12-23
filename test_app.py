"""Automated form and prediction checks with Streamlit's AppTest (not browser screenshots)."""
from pathlib import Path
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent
bundle = joblib.load(ROOT / 'model' / 'models.joblib')
at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30).run()
assert not at.exception
for case in bundle['demo_cases']:
    x = case['inputs']
    at.text_input(key='hr').set_value(str(x['hr']))
    at.selectbox(key='weekday').set_value(x['weekday'])
    at.selectbox(key='holiday').set_value(x['holiday'])
    at.selectbox(key='month').set_value(x['mnth'])
    at.selectbox(key='weather').set_value(x['weathersit'])
    at.text_input(key='temp').set_value(str(x['temp_c']))
    at.text_input(key='humidity').set_value(str(x['humidity_pct']))
    at.button[0].click().run()
    assert not at.exception
    row = pd.DataFrame([x], columns=bundle['features'])
    expected_estimate = float(bundle['regression'].predict(row)[0])
    expected_alert = int(bundle['classifier'].predict(row)[0])
    assert at.session_state['result'] == {'estimate': expected_estimate, 'alert': expected_alert}
    assert at.metric[0].value == f'{expected_estimate:.2f}'
    assert len(at.success if expected_alert == 0 else at.warning) >= 1
    print(f'PASS {case["name"]}: {expected_estimate!r}, class {expected_alert}')

for invalid, message in [('25', 'between 0 and 23'), ('abc', 'must be numeric'), ('', 'is required')]:
    # Restore a valid result before each invalid submission to test stale-result clearing.
    at.text_input(key='hr').set_value('12')
    at.button[0].click().run()
    assert at.session_state['result'] is not None
    at.text_input(key='hr').set_value(invalid)
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state['result'] is None and len(at.metric) == 0
    assert any(message in e.value for e in at.error)
    print(f'PASS Invalid hour {invalid!r}: {at.error[0].value}; old results cleared')
