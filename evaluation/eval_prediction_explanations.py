"""--smoke uses a disposable synthetic classifier; --live uses original MS1 artifacts only."""
import argparse
import json
from pathlib import Path
import numpy as np
from prediction.explainer import explain_podium, predict_with_explanations


def smoke():
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import RandomForestClassifier
    from prediction.feature_specs import FEATURE_NAMES
    rng = np.random.default_rng(42)
    n = 300
    frame = pd.DataFrame({'grid': rng.integers(1, 21, n), 'gap_to_pole_pct': rng.uniform(0, 5, n),
        'prev_driver_points': rng.uniform(0, 100, n), 'prev_constructor_points': rng.uniform(0, 200, n),
        'prev_driver_wins': rng.integers(0, 5, n), 'prev_constructor_wins': rng.integers(0, 9, n),
        'driver_age': rng.uniform(19, 42, n), 'is_home_race': rng.integers(0, 2, n)})[FEATURE_NAMES]
    frame.loc[::3, 'gap_to_pole_pct'] = np.nan
    prep = ColumnTransformer([('pace_imputer', SimpleImputer(strategy='constant', fill_value=25., add_indicator=True), ['gap_to_pole_pct'])], remainder='passthrough')
    z = prep.fit_transform(frame)
    model = RandomForestClassifier(n_estimators=12, max_depth=4, random_state=42).fit(z, (frame.grid <= 5).astype(int))
    for i in (0, 1):
        values = {k: None if pd.isna(v) else v for k,v in frame.iloc[i].items()}
        e = explain_podium(values, model=model, preprocessor=prep, reference=frame, num_samples=1000)
        assert len(e.contributions) == 8 and e.lime_rules
        assert abs(e.base_probability + sum(c.contribution for c in e.contributions) - e.probability) < 1e-5
        assert e.plot is not None
        print(f'PASS synthetic case {i+1}: SHAP local accuracy, LIME, figure, feature mapping')
    print('Synthetic smoke tests passed. No MS1 classifier trained, modified or evaluated.')


def live():
    from retrieval.prediction_context import get_prediction_context
    from prediction.historical_features import historical_inputs, historical_outcome
    from dataclasses import replace
    import matplotlib.pyplot as plt
    from prediction.predictor import load_model_artifacts
    from prediction.explainer import load_reference, load_global_findings
    load_model_artifacts(); load_reference(); load_global_findings()
    cases = json.loads((Path(__file__).parent / 'test_sets' / 'prediction_cases.json').read_text())
    rows = []
    for case in cases:
        inputs = historical_inputs(case['driver_id'], case['race_id'])
        if inputs['constructor_id'] != case['constructor_id'] or inputs['driver'] != case['driver'] or inputs['race'] != case['race']:
            raise ValueError(f"Identity mismatch: {case['id']}")
        for key, expected in case['feature_values'].items():
            actual = inputs['feature_values'][key]
            if not (actual is None if expected is None else actual is not None and np.isclose(actual, expected, atol=1e-9, rtol=0)):
                raise ValueError(f"Feature mismatch: {case['id']} {key}")
        context = get_prediction_context(case['driver_id'], case['constructor_id'], case['race_id'])
        bundle, e = predict_with_explanations(case['driver'], case['race'], inputs['feature_values'], context)
        outcome = historical_outcome(case['driver_id'], case['race_id'])
        if outcome != {k: case[k] for k in ('actual_finish', 'actual_class')}:
            raise ValueError(f"Outcome mismatch: {case['id']}")
        bundle = replace(bundle, actual_finish=outcome['actual_finish'])
        plt.close(e.plot)
        predicted = int(bundle.predicted_class == 'Podium')
        row = dict(id=case['id'], split=case.get('split', 'unspecified'), driver=case['driver'], race=case['race'], probability=bundle.probability,
                   predicted_class=predicted, actual_class=case['actual_class'], actual_finish=case['actual_finish'],
                   correct=predicted == case['actual_class'], shap_base=e.base_probability,
                   shap_residual=e.probability-e.base_probability-sum(c.contribution for c in e.contributions),
                   lime_r2=e.lime_r2, lime_local_probability=e.lime_local_probability, lime_rules=e.lime_rules,
                   bundle=bundle.to_dict())
        rows.append(row)
        print(case['id'], f'P(podium)={bundle.probability:.4f}', 'predicted=', predicted, 'actual=', case['actual_class'], f'LIME R²={e.lime_r2:.3f}')
    output = Path(__file__).parent / 'prediction_evaluation_results.json'
    output.write_text(json.dumps(rows, indent=2, allow_nan=False))
    print(f'Correct classifications: {sum(r["correct"] for r in rows)}/{len(rows)}')
    print('Results:', output)
    if len(rows) < 5 or {r['predicted_class'] for r in rows} != {0, 1}:
        raise SystemExit('Evaluation coverage incomplete: need >=5 cases and both predicted classes; select additional historical cases.')
    print('Real model evaluation completed; review incorrect predictions and LIME fidelity before submission.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--live', action='store_true')
    args = p.parse_args()
    smoke() if args.smoke else live()
