"""Streamlit website that predicts expected bike rentals and a capacity alert."""
from pathlib import Path
import math
import calendar

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Bicycle Demand Planner', page_icon='🚲', layout='centered')

GLASS_CSS = """
<style>
.stApp {
    background:
        radial-gradient(circle at 15% 20%, rgba(255, 120, 160, 0.35), transparent 45%),
        radial-gradient(circle at 85% 15%, rgba(100, 180, 255, 0.35), transparent 45%),
        radial-gradient(circle at 50% 90%, rgba(130, 110, 255, 0.30), transparent 55%),
        linear-gradient(135deg, #2b1055 0%, #4a2a7a 35%, #1f4287 70%, #163a5f 100%);
    background-attachment: fixed;
}

[data-testid="stHeader"] { background: transparent; }

.hero {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 22px;
    backdrop-filter: blur(18px) saturate(160%);
    -webkit-backdrop-filter: blur(18px) saturate(160%);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.25);
    padding: 1.6rem 1.8rem;
    margin-bottom: 1.2rem;
}
.hero h1 {
    margin: 0 0 0.3rem 0;
    color: #ffffff;
    font-size: 2.1rem;
    text-shadow: 0 2px 12px rgba(0,0,0,0.25);
}
.hero p { color: rgba(255,255,255,0.88); margin: 0; font-size: 1.02rem; }

[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.25);
    border-radius: 20px;
    backdrop-filter: blur(16px) saturate(160%);
    -webkit-backdrop-filter: blur(16px) saturate(160%);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.22);
    padding: 1.4rem 1.6rem 0.6rem 1.6rem;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.25);
    border-radius: 20px;
    backdrop-filter: blur(16px) saturate(160%);
    -webkit-backdrop-filter: blur(16px) saturate(160%);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.22);
    padding: 0.8rem 1rem;
}

h2, h3, label, .stMarkdown, .stCaption, p { color: #f3f0ff !important; }

[data-testid="stTextInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.85) !important;
    border-radius: 10px !important;
    border: 1px solid rgba(255, 255, 255, 0.4) !important;
    color: #1a1a2e !important;
}

.stButton button, [data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #ff7eb3, #7a5cff);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 600;
    box-shadow: 0 6px 18px rgba(122, 92, 255, 0.45);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton button:hover, [data-testid="stFormSubmitButton"] button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(122, 92, 255, 0.55);
}

[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 16px;
    backdrop-filter: blur(14px);
    padding: 0.8rem 1rem;
}
[data-testid="stMetricValue"] { color: #ffffff !important; }
[data-testid="stMetricLabel"] { color: rgba(255,255,255,0.85) !important; }

div[data-testid="stAlert"] {
    border-radius: 14px;
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.3);
}
div[data-testid="stAlert"] p, div[data-testid="stAlert"] span {
    color: #1a1a2e !important;
    font-weight: 500;
}

[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 14px;
    backdrop-filter: blur(14px);
}
</style>
"""
st.markdown(GLASS_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_models():
    return joblib.load(ROOT / 'model' / 'models.joblib')


st.markdown(
    '<div class="hero"><h1>🚲 Bicycle Demand Planner</h1>'
    '<p>For rental operators planning bicycle availability for an upcoming hour.</p></div>',
    unsafe_allow_html=True,
)
try:
    bundle = load_models()
except FileNotFoundError:
    st.error('Model file is missing. Run python train_model.py first.')
    st.stop()

cutoff = bundle['cutoff']
st.info(f'Capacity threshold: {cutoff} rentals/hour. An alert suggests checking whether extra bicycles are needed.')
if 'result' not in st.session_state:
    st.session_state.result = None

DAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
WEATHER = {1: 'Clear / partly cloudy', 2: 'Mist / cloudy', 3: 'Light rain or snow', 4: 'Heavy rain or snow'}


def parse_number(raw, field, low, high, integer=False):
    if not raw.strip():
        raise ValueError(f'{field} is required.')
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f'{field} must be numeric.') from None
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{field} must be between {low} and {high}.')
    if integer and not value.is_integer():
        raise ValueError(f'{field} must be a whole number.')
    return int(value) if integer else value


with st.form('prediction_form'):
    st.subheader('Enter the planned hour and forecast')
    left, right = st.columns(2)
    with left:
        hr = st.text_input('Hour (0–23)', value='8', key='hr')
        weekday = st.selectbox('Weekday (Sunday–Saturday)', list(range(7)), format_func=lambda x: DAYS[x], key='weekday')
        holiday = st.selectbox('Public holiday (No/Yes)', [0, 1], format_func=lambda x: ['No', 'Yes'][x], key='holiday')
        month = st.selectbox('Month (1–12)', list(range(1, 13)), format_func=lambda x: calendar.month_name[x], key='month')
    with right:
        weather = st.selectbox('Weather condition (1–4)', list(WEATHER), format_func=lambda x: WEATHER[x], key='weather')
        temp = st.text_input('Forecast temperature (°C; -8 to 39)', value='20', key='temp')
        humidity = st.text_input('Forecast humidity (%; 0–100)', value='60', key='humidity')
    submitted = st.form_submit_button('Predict', type='primary', use_container_width=True)

if submitted:
    # Always clear the previous prediction before validating a new submission.
    st.session_state.result = None
    try:
        inputs = {'hr': parse_number(hr, 'Hour', 0, 23, integer=True),
                  'weekday': weekday, 'holiday': holiday, 'mnth': month, 'weathersit': weather,
                  'temp_c': parse_number(temp, 'Forecast temperature', -8, 39),
                  'humidity_pct': parse_number(humidity, 'Forecast humidity', 0, 100)}
    except ValueError as error:
        st.error(str(error))
    else:
        row = pd.DataFrame([inputs], columns=bundle['features'])
        estimate = float(bundle['regression'].predict(row)[0])
        alert = int(bundle['classifier'].predict(row)[0])
        st.session_state.result = {'estimate': estimate, 'alert': alert}

if st.session_state.result is not None:
    result = st.session_state.result
    estimate, alert = result['estimate'], result['alert']
    st.subheader('Prediction results')
    with st.container(border=True):
        a, b = st.columns(2)
        with a:
            st.metric('Estimated hourly rentals', f'{estimate:.2f}')
            st.caption(f"Units: rentals/hour · Model: {bundle['regression_name']}")
        with b:
            if alert == 1:
                st.warning(bundle['class_labels'][alert])
            else:
                st.success(bundle['class_labels'][alert])
            st.caption(f"Model: {bundle['classifier_name']}")
        if int(estimate >= cutoff) != alert:
            st.warning('The estimate and alert disagree. Regression predicts a quantity; classification predicts a threshold class. Check the current stock and updated forecast before arranging extra bicycles.')
        if estimate < 0:
            st.warning('A linear model can predict a negative count; treat this estimate as unreliable and verify demand manually.')
        with st.expander('Raw predictions for verification'):
            st.code(f'Raw estimate: {estimate!r}\nRaw class: {alert}', language='text')

st.caption('Limitation: the model learns from 2011–2012 historical rentals and may not reflect current demand, unusual events, or actual bicycles in stock. Always confirm availability before acting.')
