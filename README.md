# 🚲 Bicycle Demand Planner

A Streamlit web application that helps a bicycle rental operator decide, for any planned hour, **how many bikes to expect** and **whether that hour is likely to hit capacity**. Built for Air University's Data Science Lab 12 (Open-Ended Lab), using the UCI Bike Sharing dataset, scikit-learn pipelines, and a glassmorphism UI.

![Below-cutoff prediction in the live app](screenshots/below-cutoff.png)

## ✨ Features

- **Dual prediction engine** — one request returns both a numeric demand estimate (Linear Regression) and a binary capacity alert (the best of four classifiers), so the operator sees "how much" and "should I act" side by side.
- **Data-driven model selection** — four classifiers (Logistic Regression, Decision Tree, Random Forest, SVM) are trained and compared on a held-out validation split using a metric chosen *before* training (recall, because missing a shortage costs more than an unnecessary delivery); the winner is only confirmed afterwards on a separate, untouched test split.
- **Leakage-safe, time-aware evaluation** — the dataset is split chronologically (train → validate → test) rather than randomly, matching the real task of forecasting a *future* hour, and every preprocessing step (imputation, scaling, encoding) is fit on training rows only.
- **Form validation with clear recovery** — every input is range- and type-checked before it reaches the models; an invalid submission names the exact field to fix and immediately hides any stale prediction instead of leaving misleading numbers on screen.
- **Glassmorphism interface** — a frosted-glass card layout over a soft gradient background, built with custom CSS on top of native Streamlit components (forms, metrics, alerts), so the page stays fully interactive while looking distinct from the Streamlit default theme.
- **Reproducible, auditable pipeline** — `train_model.py` regenerates the trained pipelines, the metrics below, and this README's results section from the raw CSV in one command; `check_predictions.py` and `test_app.py` independently re-verify that the live app's numbers match direct Python predictions.

## 📸 Screenshots

| Below the cutoff | At/above the cutoff | Invalid entry |
| --- | --- | --- |
| ![Below cutoff](screenshots/below-cutoff.png) | ![At or above cutoff](screenshots/at-or-above-cutoff.png) | ![Invalid hour](screenshots/invalid-hour.png) |
| Estimate 83.12 rentals/hour; classifier correctly reports "Below capacity threshold." | Estimate 242.87 rentals/hour; classifier raises "Capacity alert — arrange extra bicycles." | Hour `25` is rejected with a field-specific error, and the prior prediction is cleared rather than left on screen. |

## 🧩 The problem and the user

The user is a **bicycle rental operator** who must decide whether to arrange extra bicycles for a planned hour. The app predicts:

1. **Expected hourly rentals** — a numeric quantity, from Linear Regression.
2. **A capacity alert** — whether rentals will reach a fixed cutoff of **100 rentals/hour**, from the best-performing classifier.

The cutoff of 100 is a stated scenario assumption representing the operator's available bicycle stock; it is not a value measured in the dataset itself. Missing a real shortage is assumed to cost more than an unnecessary delivery, so the classifier is chosen to prioritize **recall** (catching true alerts) over precision.

## 📊 Dataset and inputs

**Source:** [UCI Machine Learning Repository — Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset), Fanaee-T, Hadi (2013), DOI: [10.24432/C5W894](https://doi.org/10.24432/C5W894). The hourly CSV contains anonymized aggregate rental counts from 2011–2012. Download the dataset from UCI, extract `hour.csv`, and place it in `data/hour.csv` (the supplied `data/` folder already includes the public file and its original description). No private data is used.

The operator knows all calendar inputs before the planned hour and can obtain a weather forecast for it. Temperature and humidity are the two continuous numerical inputs; the rest are categorical calendar/weather fields, encoded inside each model pipeline.

| Input | Unit / allowed values | Why it matters |
| --- | --- | --- |
| `hr` | Hour, 0–23 | Demand swings sharply across the day (commute peaks vs. midnight lull). |
| `weekday` | 0 = Sunday … 6 = Saturday | Weekday activity differs from weekends. |
| `holiday` | 0 = no, 1 = yes | Holidays change travel patterns. |
| `mnth` | 1–12 | Seasonal demand changes across the year. |
| `weathersit` | 1 clear, 2 mist/cloudy, 3 light precipitation, 4 heavy precipitation | Forecast conditions directly influence whether people cycle. |
| `temp_c` | Degrees Celsius, −8 to 39 | Comfort affects demand; UCI's normalized value is reversed as `temp × 47 − 8`. |
| `humidity_pct` | Relative humidity %, 0–100 | UCI's normalized value is reversed as `hum × 100`. |

**Targets:** `cnt` (rentals/hour, used for regression) and the derived `alert` (`1` if `cnt ≥ 100`, else `0`, used for classification). Neither target is ever used as an input. `casual` and `registered` are excluded because they sum to `cnt` and would leak the answer. See `data/UCI_Readme.txt` for the original dataset description.

## 🛠️ Tech stack

| Layer | Tool |
| --- | --- |
| Data handling | pandas, NumPy |
| Modeling | scikit-learn (`Pipeline`, `ColumnTransformer`, Linear Regression, Logistic Regression, Decision Tree, Random Forest, SVM) |
| Persistence | joblib |
| Web app | Streamlit (forms, caching, session state) + custom CSS (glassmorphism) |
| Testing | Streamlit `AppTest` (automated UI checks), direct-prediction scripts |

## 🚀 Setup and launch

Python 3.11 or 3.12 recommended (tested with Python 3.12.16). Open the project root in VS Code, then use its terminal:

```bash
python -m pip install -r requirements.txt
python train_model.py
python check_predictions.py
python test_app.py
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). Press `Ctrl+C` in the terminal to stop it. The generated `model/models.joblib` is excluded from Git; run `train_model.py` to rebuild it locally. That script reads the public CSV and automatically rewrites the experiment results section below — don't edit that section by hand.

<!-- RESULTS_START -->
## Pandas investigation and experimental results

- Rows before cleaning: **17,379**; rows after cleaning: **17,379**.

- Exact duplicate rows: **0**. Missing counts in the raw data: instant=0, dteday=0, season=0, yr=0, mnth=0, hr=0, holiday=0, weekday=0, workingday=0, weathersit=0, temp=0, atemp=0, hum=0, windspeed=0, casual=0, registered=0, cnt=0.

- Raw data types: instant: int64, dteday: object, season: int64, yr: int64, mnth: int64, hr: int64, holiday: int64, weekday: int64, workingday: int64, weathersit: int64, temp: float64, atemp: float64, hum: float64, windspeed: float64, casual: int64, registered: int64, cnt: int64.

- Cleaning decision: retain separate hourly records even when their weather and calendar inputs match, because actual rentals can differ. Remove exact duplicates and invalid/missing timestamps or targets if present. Convert temperature and humidity into readable units.

- Leakage prevention: `cnt` and derived `alert` are targets; `instant` is an identifier; `dteday` is used only for time ordering; `casual` and `registered` are excluded because they sum to `cnt`. No other columns enter either model.


### Chronological split (approximately 60/20/20)

| Partition | Rows | First hour | Last hour | Class 0 | Class 1 |
| --- | --- | --- | --- | --- | --- |
| Training | 10427 | 2011-01-01 00:00:00 | 2012-03-15 13:00:00 | 4884 | 5543 |
| Validation | 3476 | 2012-03-15 14:00:00 | 2012-08-07 11:00:00 | 1015 | 2461 |
| Test | 3476 | 2012-08-07 12:00:00 | 2012-12-31 23:00:00 | 1111 | 2365 |


No random split or stratification is used, because the goal is future-hour planning. Seed 42 is used for stochastic classifiers. Both classes occur in every partition. Preprocessing is fitted only on training rows; no validation/test data is used to fit the models or transformations.


### Training-only grouped summary

| Hour | Rows | Mean rentals/hour |
| --- | --- | --- |
| 00:00 | 436 | 41.83 |
| 01:00 | 435 | 25.97 |
| 02:00 | 426 | 18.61 |
| 03:00 | 412 | 9.90 |
| 04:00 | 410 | 5.09 |
| 05:00 | 428 | 14.86 |
| 06:00 | 436 | 58.17 |
| 07:00 | 438 | 160.40 |
| 08:00 | 438 | 276.40 |
| 09:00 | 438 | 168.84 |
| 10:00 | 438 | 130.36 |
| 11:00 | 438 | 155.73 |
| 12:00 | 439 | 191.09 |
| 13:00 | 439 | 192.68 |
| 14:00 | 438 | 183.09 |
| 15:00 | 438 | 190.53 |
| 16:00 | 439 | 236.90 |
| 17:00 | 439 | 352.43 |
| 18:00 | 437 | 324.71 |
| 19:00 | 437 | 236.20 |
| 20:00 | 437 | 171.97 |
| 21:00 | 437 | 133.85 |
| 22:00 | 437 | 102.55 |
| 23:00 | 437 | 67.42 |


In the training rows, hour 04:00 averaged 5.09 rentals while hour 17:00 averaged 352.43. Hour therefore matters and is one-hot encoded instead of assuming a linear increase with time. Weekday, holiday and month represent calendar context; forecast conditions represent weather context.


### Validation: regression and median baseline

- Training median: **110.00 rentals/hour**.
- Median baseline MAE: **199.6010 rentals/hour**.
- Linear Regression MAE: **114.7649 rentals/hour**.

- Linear Regression improved over the constant baseline. Lower MAE means smaller average absolute error.


### Validation: four classifiers

Primary metric: recall for class 1, fixed before training because a missed shortage is more costly than an unnecessary delivery in our assumed scenario. Precision is the tie-breaker.

| Classifier | Key settings | Recall (primary) | Precision | Trade-off |
| --- | --- | --- | --- | --- |
| Logistic Regression | max_iter=1000; balanced class weights | 0.8919 | 0.9717 | Simple; linear boundary |
| Decision Tree | max_depth=8; min_samples_leaf=10; balanced | 0.9695 | 0.9237 | Readable rules; can overfit |
| Random Forest | 100 trees; max_depth=12; min_samples_leaf=3; balanced | 0.9293 | 0.9634 | Nonlinear; less interpretable |
| Support Vector Machine (SVM) | RBF; C=1; gamma=scale; balanced | 0.8972 | 0.9870 | Nonlinear; slower to train |


Selected **Decision Tree**: highest validation recall (0.9695); precision (0.9237) breaks ties only. It catches more actual demand alerts under the stated priority; false alerts can still occur.


### Reserved test results

- Linear Regression test MAE: **116.7537 rentals/hour**.
- Decision Tree test recall: **0.8664**.
- Test precision: **0.9314**.


Confusion matrix — rows are actual classes and columns are predicted classes:

| Actual / predicted | 0: below cutoff | 1: alert |
| --- | --- | --- |
| 0: below cutoff | 960 | 151 |
| 1: alert | 316 | 2049 |


There were 316 missed shortage alerts (false negatives) and 151 unnecessary alerts (false positives) on the reserved test rows. Staff should check current availability, forecast changes and local events before acting.


### Direct Python checks (held-out examples)

| Case | Input values in training column order | Observed rentals | Raw Python estimate | Python class |
| --- | --- | --- | --- | --- |
| Below cutoff | hr=0, weekday=3, holiday=0, mnth=8, weathersit=1, temp_c=24.9, humidity_pct=84.0 | 58 | 83.11705224779246 | 0 |
| At or above cutoff | hr=12, weekday=2, holiday=0, mnth=8, weathersit=2, temp_c=29.6, humidity_pct=55.0 | 283 | 242.87104554434353 | 1 |

The predictions above are unrounded direct calls to each saved pipeline; compare them to the website’s raw prediction expander. Run `python check_predictions.py` to independently reproduce them after reloading the saved bundle.
<!-- RESULTS_END -->

## 🧪 Browser demonstration

The three cases below were entered directly in the running Streamlit app (not simulated) and screenshotted; the images are in `screenshots/` and shown in the table above.

| Case | Inputs | Expected behavior | Actual browser result |
| --- | --- | --- | --- |
| Below cutoff | hr=0, Wed, Aug, clear, 24.9 °C, 84% humidity | Numeric estimate + "Below capacity threshold" | **Matched.** Estimate `83.12` rentals/hour (raw `83.11705224779246`), class `0` — identical to `check_predictions.py` output. |
| At or above cutoff | hr=12, Tue, Aug, mist/cloudy, 29.6 °C, 55% humidity | Numeric estimate + "Capacity alert — arrange extra bicycles" | **Matched.** Estimate `242.87` rentals/hour (raw `242.87104554434353`), class `1` — identical to `check_predictions.py` output. |
| Invalid hour `25` | hr=25 (all else unchanged) | Field-specific range error; previous prediction hidden | **Matched.** App showed "Hour must be between 0 and 23." and the prior prediction card disappeared immediately. |

The automated Streamlit `AppTest` suite (`test_app.py`) independently re-checks the same two valid cases against direct Python predictions, plus three invalid-entry variants (`25`, `abc`, empty), and confirms the previous result is cleared each time. Run `python test_app.py` to reproduce it; this is additional automated evidence, not a replacement for the manual browser check above.

## 🗂️ Project structure

```
DS-Open-Ended-Lab/
├── app.py                # Streamlit website (glassmorphism UI)
├── train_model.py         # Pandas investigation, training, evaluation, README generation
├── check_predictions.py   # Re-verifies saved pipeline outputs against README's demo cases
├── test_app.py             # Automated Streamlit AppTest suite
├── requirements.txt
├── data/
│   ├── hour.csv            # UCI Bike Sharing hourly data (public)
│   └── UCI_Readme.txt
├── model/                  # Generated by train_model.py — not committed
│   └── models.joblib
└── screenshots/             # Browser demonstration evidence
```

## ⚠️ Interpretation and limitations

The regression model estimates a quantity; the classifier learns a separate binary objective and can disagree with the threshold applied to the estimate. When they disagree, the app keeps both results visible and recommends checking current stock, updated weather and local events before arranging a delivery. The models learn from 2011–2012 historical rentals and may not reflect current demand, unusual events, or actual bicycles in stock. The drop in recall from validation (0.9695) to the later test period (0.8664) shows that performance can change across time — a caution against treating these numbers as fixed guarantees. Observed rental counts are also not direct measurements of unmet demand or inventory.

## 📦 Submission

Project files live in `Semester_7/Data_Science_Lab/Lab_12` within the Git repository. The three browser screenshots are committed under `screenshots/`. Generated model files, virtual environments and private data are excluded via `.gitignore`.
