"""Train and evaluate both prediction pipelines on the UCI hourly bike data."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error, recall_score, precision_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
CUTOFF = 100
SEED = 42
# Weather inputs are forecasts; calendar inputs are known before the hour.
CATEGORICAL = ['hr', 'weekday', 'holiday', 'mnth', 'weathersit']
NUMERICAL = ['temp_c', 'humidity_pct']
FEATURES = CATEGORICAL + NUMERICAL
UNITS = {'hr': 'hour (0–23)', 'weekday': 'day code (0=Sunday, 6=Saturday)',
         'holiday': 'flag (0=no, 1=yes)', 'mnth': 'month (1–12)',
         'weathersit': 'weather code (1–4)', 'temp_c': 'degrees Celsius',
         'humidity_pct': 'percent', 'cnt': 'rentals/hour'}
LABELS = {0: 'Below capacity threshold', 1: 'Capacity alert — arrange extra bicycles'}


def make_pipeline(model):
    """Each model gets an independent preprocessing pipeline fitted on training only."""
    preprocessing = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
                              ('scale', StandardScaler())]), NUMERICAL),
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                                  ('encode', OneHotEncoder(handle_unknown='ignore'))]), CATEGORICAL),
    ])
    return Pipeline([('preprocessing', preprocessing), ('model', model)])


def markdown_table(headers, rows):
    return ('| ' + ' | '.join(headers) + ' |\n| ' + ' | '.join(['---'] * len(headers)) + ' |\n'
            + '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in rows))


def update_readme(report):
    # Preserve user-written demonstration notes outside the generated section.
    path = ROOT / 'README.md'
    original = path.read_text(encoding='utf-8')
    start, stop = '<!-- RESULTS_START -->', '<!-- RESULTS_END -->'
    before, rest = original.split(start, 1)
    _, after = rest.split(stop, 1)
    path.write_text(before + start + '\n' + report + '\n' + stop + after, encoding='utf-8')


def main():
    df = pd.read_csv(ROOT / 'data' / 'hour.csv')
    print('\n=== Pandas investigation ===')
    df.info()
    missing = df.isna().sum()
    duplicates = int(df.duplicated().sum())
    before = len(df)
    print('\nMissing values:\n', missing)
    print('Exact duplicate rows:', duplicates)

    # Keep genuinely separate hourly measurements, even with identical features.
    # Drop only fully duplicated records or rows without a valid time/target.
    df = df.drop_duplicates().copy()
    df['timestamp'] = pd.to_datetime(df['dteday'], errors='coerce') + pd.to_timedelta(df['hr'], unit='h')
    df['cnt'] = pd.to_numeric(df['cnt'], errors='coerce')
    df = df.dropna(subset=['timestamp', 'cnt'])
    df = df[df['cnt'] >= 0].sort_values('timestamp').reset_index(drop=True)
    after = len(df)
    print(f'Rows before cleaning: {before}; after cleaning: {after}')

    # Reverse the UCI documented normalization for meaningful input units.
    df['temp_c'] = (df['temp'] * 47 - 8).round(2)
    df['humidity_pct'] = (df['hum'] * 100).round(2)
    df['alert'] = (df['cnt'] >= CUTOFF).astype(int)

    # Chronological split: reserve the newest 20% as unseen test data FIRST.
    test_start = int(0.8 * len(df))
    test = df.iloc[test_start:].copy()
    remaining = df.iloc[:test_start].copy()
    train_end = int(0.75 * len(remaining))
    train = remaining.iloc[:train_end].copy()
    validation = remaining.iloc[train_end:].copy()
    partitions = {'Training': train, 'Validation': validation, 'Test': test}
    class_rows = []
    for name, part in partitions.items():
        counts = part['alert'].value_counts().reindex([0, 1], fill_value=0)
        if (counts == 0).any():
            raise ValueError(f'{name} needs both alert classes.')
        row = [name, len(part), str(part['timestamp'].min()), str(part['timestamp'].max()), int(counts[0]), int(counts[1])]
        class_rows.append(row)
        print(row)

    hourly = train.groupby('hr')['cnt'].agg(['count', 'mean']).round(2)
    hourly.index.name = 'hour'
    print('\nTraining-only hourly rental summary:\n', hourly)
    lowest_hour = int(hourly['mean'].idxmin())
    highest_hour = int(hourly['mean'].idxmax())
    pattern = (f'In the training rows, hour {lowest_hour:02d}:00 averaged {hourly.loc[lowest_hour, "mean"]:.2f} '
               f'rentals while hour {highest_hour:02d}:00 averaged {hourly.loc[highest_hour, "mean"]:.2f}. '
               'Hour therefore matters and is one-hot encoded instead of assuming a linear increase with time. '
               'Weekday, holiday and month represent calendar context; forecast conditions represent weather context.')

    # These features are the only columns supplied to either model.
    X_train, X_val = train[FEATURES], validation[FEATURES]
    regression = make_pipeline(LinearRegression())
    regression.fit(X_train, train['cnt'])
    median = float(train['cnt'].median())
    baseline_mae = mean_absolute_error(validation['cnt'], np.full(len(validation), median))
    val_mae = mean_absolute_error(validation['cnt'], regression.predict(X_val))
    print(f'Baseline validation MAE: {baseline_mae:.4f}; Linear Regression validation MAE: {val_mae:.4f}')

    # Primary metric is specified BEFORE comparison: recall of capacity alerts.
    # A missed shortage is more costly than an unnecessary bicycle delivery in this scenario.
    # Precision is a predeclared tie-breaker, so high-recall models cannot be chosen using test results.
    candidates = {
        'Logistic Regression': (LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED),
                                'max_iter=1000; balanced class weights', 'Simple; linear boundary'),
        'Decision Tree': (DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, class_weight='balanced', random_state=SEED),
                          'max_depth=8; min_samples_leaf=10; balanced', 'Readable rules; can overfit'),
        'Random Forest': (RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=3, class_weight='balanced', random_state=SEED, n_jobs=-1),
                          '100 trees; max_depth=12; min_samples_leaf=3; balanced', 'Nonlinear; less interpretable'),
        'Support Vector Machine (SVM)': (SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced'),
                                         'RBF; C=1; gamma=scale; balanced', 'Nonlinear; slower to train'),
    }
    results = []
    fitted = {}
    for name, (model, settings, tradeoff) in candidates.items():
        pipe = make_pipeline(model)
        pipe.fit(X_train, train['alert'])
        predicted = pipe.predict(X_val)
        recall = recall_score(validation['alert'], predicted, zero_division=0)
        precision = precision_score(validation['alert'], predicted, zero_division=0)
        fitted[name] = pipe
        results.append((name, settings, recall, precision, tradeoff))
        print(f'{name}: validation recall={recall:.4f}, precision={precision:.4f}')
    selected = max(results, key=lambda r: (r[2], r[3]))
    name = selected[0]
    classifier = fitted[name]

    # Only the selected classifier and regression are evaluated on the test data.
    X_test = test[FEATURES]
    reg_test = regression.predict(X_test)
    cls_test = classifier.predict(X_test)
    test_mae = mean_absolute_error(test['cnt'], reg_test)
    test_recall = recall_score(test['alert'], cls_test, zero_division=0)
    test_precision = precision_score(test['alert'], cls_test, zero_division=0)
    cm = confusion_matrix(test['alert'], cls_test, labels=[0, 1])
    tn, fp, fn, tp = (int(val) for val in cm.ravel())
    print(f'\nSelected: {name}\nTest MAE: {test_mae:.4f}\nTest recall: {test_recall:.4f}\nConfusion matrix:\n{cm}')

    # Pick two examples from the test data for website verification AFTER evaluation.
    # Avoid changing any model in response to these demonstration observations.
    demo_cases = []
    for label, case_name in [(0, 'Below cutoff'), (1, 'At or above cutoff')]:
        matching = np.flatnonzero((test['alert'].to_numpy() == label) & (cls_test == label)
                                  & ((reg_test >= CUTOFF).astype(int) == label) & (reg_test >= 0))
        if not len(matching):
            matching = np.flatnonzero(test['alert'].to_numpy() == label)
        i = int(matching[0])
        row = test.iloc[i]
        inputs = {f: (int(row[f]) if f in CATEGORICAL else float(row[f])) for f in FEATURES}
        one_row = pd.DataFrame([inputs], columns=FEATURES)
        demo_cases.append({'name': case_name, 'inputs': inputs, 'actual_rentals': int(row['cnt']),
                           'estimate': float(regression.predict(one_row)[0]),
                           'alert': int(classifier.predict(one_row)[0]), 'timestamp': str(row['timestamp'])})

    bundle = {'regression': regression, 'classifier': classifier, 'classifier_name': name,
              'regression_name': 'Linear Regression', 'features': FEATURES, 'units': UNITS,
              'cutoff': CUTOFF, 'class_labels': LABELS, 'demo_cases': demo_cases}
    (ROOT / 'model').mkdir(exist_ok=True)
    joblib.dump(bundle, ROOT / 'model' / 'models.joblib')

    summary = [
        '## Pandas investigation and experimental results',
        f'- Rows before cleaning: **{before:,}**; rows after cleaning: **{after:,}**.',
        f'- Exact duplicate rows: **{duplicates}**. Missing counts in the raw data: ' + ', '.join(f'{col}={count}' for col, count in missing.items()) + '.',
        '- Raw data types: ' + ', '.join(f'{col}: {dtype}' for col, dtype in pd.read_csv(ROOT / 'data' / 'hour.csv', nrows=100).dtypes.items()) + '.',
        '- Cleaning decision: retain separate hourly records even when their weather and calendar inputs match, because actual rentals can differ. Remove exact duplicates and invalid/missing timestamps or targets if present. Convert temperature and humidity into readable units.',
        '- Leakage prevention: `cnt` and derived `alert` are targets; `instant` is an identifier; `dteday` is used only for time ordering; `casual` and `registered` are excluded because they sum to `cnt`. No other columns enter either model.',
        '\n### Chronological split (approximately 60/20/20)',
        markdown_table(['Partition', 'Rows', 'First hour', 'Last hour', 'Class 0', 'Class 1'], class_rows),
        '\nNo random split or stratification is used, because the goal is future-hour planning. Seed 42 is used for stochastic classifiers. Both classes occur in every partition. Preprocessing is fitted only on training rows; no validation/test data is used to fit the models or transformations.',
        '\n### Training-only grouped summary',
        markdown_table(['Hour', 'Rows', 'Mean rentals/hour'], [[f'{int(i):02d}:00', int(r['count']), f'{r["mean"]:.2f}'] for i, r in hourly.iterrows()]),
        '\n' + pattern,
        '\n### Validation: regression and median baseline',
        f'- Training median: **{median:.2f} rentals/hour**.\n- Median baseline MAE: **{baseline_mae:.4f} rentals/hour**.\n- Linear Regression MAE: **{val_mae:.4f} rentals/hour**.',
        f'- Linear Regression {"improved over" if val_mae < baseline_mae else "did not improve over"} the constant baseline. Lower MAE means smaller average absolute error.',
        '\n### Validation: four classifiers',
        'Primary metric: recall for class 1, fixed before training because a missed shortage is more costly than an unnecessary delivery in our assumed scenario. Precision is the tie-breaker.',
        markdown_table(['Classifier', 'Key settings', 'Recall (primary)', 'Precision', 'Trade-off'], [[r[0],r[1],f'{r[2]:.4f}',f'{r[3]:.4f}',r[4]] for r in results]),
        f'\nSelected **{name}**: highest validation recall ({selected[2]:.4f}); precision ({selected[3]:.4f}) breaks ties only. It catches more actual demand alerts under the stated priority; false alerts can still occur.',
        '\n### Reserved test results',
        f'- Linear Regression test MAE: **{test_mae:.4f} rentals/hour**.\n- {name} test recall: **{test_recall:.4f}**.\n- Test precision: **{test_precision:.4f}**.',
        '\nConfusion matrix — rows are actual classes and columns are predicted classes:',
        markdown_table(['Actual / predicted', '0: below cutoff', '1: alert'], [['0: below cutoff', tn, fp], ['1: alert', fn, tp]]),
        f'\nThere were {fn} missed shortage alerts (false negatives) and {fp} unnecessary alerts (false positives) on the reserved test rows. Staff should check current availability, forecast changes and local events before acting.',
        '\n### Direct Python checks (held-out examples)',
        markdown_table(['Case', 'Input values in training column order', 'Observed rentals', 'Raw Python estimate', 'Python class'], [[c['name'], ', '.join(f'{f}={c["inputs"][f]}' for f in FEATURES), c['actual_rentals'], repr(c['estimate']), c['alert']] for c in demo_cases]),
        'The predictions above are unrounded direct calls to each saved pipeline; compare them to the website’s raw prediction expander. Run `python check_predictions.py` to independently reproduce them after reloading the saved bundle.',
    ]
    update_readme('\n\n'.join(summary))
    print('\nSaved model/models.joblib and updated README.md.')
    print(json.dumps(demo_cases, indent=2))


if __name__ == '__main__':
    main()
