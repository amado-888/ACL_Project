# Live SHAP/LIME local output + M1 global SHAP + pre-race KG facts
"""Live local explanations of the saved MS1 classifier; never fits a classifier.

Reference CSV must contain the original raw X_train (1950–2018) features.
SHAP values are in probability units; LIME weights are separate local estimates.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import pandas as pd
from prediction.feature_specs import FEATURE_NAMES
from prediction.feature_builder import build_features
from prediction.predictor import load_model_artifacts, MODEL_DIR, validate_artifact
from prediction.bundle import assemble_prediction_bundle
from shared.schemas import FeatureContribution

REFERENCE_PATH = MODEL_DIR / 'xai_training_reference.csv'
GLOBAL_PATH = MODEL_DIR / 'global_shap_summary.json'
SEED = 42


@dataclass
class LocalExplanation:
    probability: float
    base_probability: float
    contributions: list
    lime_rules: list
    lime_r2: float
    lime_local_probability: float
    plot: object


@lru_cache(maxsize=1)
def load_reference():
    validate_artifact(REFERENCE_PATH)
    frame = pd.read_csv(REFERENCE_PATH)
    if list(frame.columns) != FEATURE_NAMES or len(frame) < 200:
        raise ValueError('Reference must be the original X_train with eight ordered features and at least 200 rows')
    return frame


def load_global_findings():
    validate_artifact(GLOBAL_PATH)
    findings = json.loads(GLOBAL_PATH.read_text())
    if not isinstance(findings, list) or not findings or not all(isinstance(x, str) and x.strip() for x in findings):
        raise ValueError('Global SHAP summary must be a nonempty JSON list of original MS1 finding strings')
    return findings


def _matrix(preprocessor, frame):
    matrix = preprocessor.transform(frame)
    if hasattr(matrix, 'toarray'):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError('Preprocessed inputs must be a finite 2D matrix')
    return matrix


def _names(preprocessor):
    names = []
    for name in preprocessor.get_feature_names_out():
        name = str(name).split('__', 1)[-1]
        if name == 'missingindicator_gap_to_pole_pct':
            name = 'gap_to_pole_pct_missing'
        names.append(name)
    expected = set(FEATURE_NAMES) | {'gap_to_pole_pct_missing'}
    if len(names) != 9 or set(names) != expected:
        raise ValueError(f'Unexpected MS1 transformed feature names: {names}')
    return names


def _probability_function(model):
    classes = list(model.classes_)
    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ValueError('Expected binary classes 0 and 1')
    def predict(z):
        p = np.asarray(model.predict_proba(z), dtype=float)[:, classes.index(1)]
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('Invalid model probabilities')
        return p
    return predict, classes.index(1)


def _merge_contributions(names, weights, raw):
    combined = dict(zip(names, map(float, weights)))
    combined['gap_to_pole_pct'] += combined.pop('gap_to_pole_pct_missing')
    return [FeatureContribution(feature=n, value=None if pd.isna(raw[n]) else float(raw[n]),
                                contribution=combined[n]) for n in FEATURE_NAMES]



def _shap_values(model, z, reference, positive_index, predict):
    import shap
    from sklearn.ensemble import RandomForestClassifier

    idx = np.random.default_rng(SEED).choice(
        len(reference), 200, replace=False
    )

    bg = reference[idx]

    masker = shap.maskers.Independent(
        bg, max_samples=200
    )

    target = float(predict(z)[0])
    tolerance = 1e-5

    def exact_values():
        explanation = shap.explainers.Exact(
            predict, masker
        )(z, silent=True)

        weights = np.asarray(explanation.values)[0]
        base = float(
            np.asarray(explanation.base_values).reshape(-1)[0]
        )

        return base, weights

    def valid(base, weights):
        return (
            weights.shape == (z.shape[1],)
            and np.isfinite(weights).all()
            and np.isfinite(base)
            and np.isclose(
                base + weights.sum(),
                target,
                atol=tolerance,
                rtol=0
            )
        )

    if isinstance(model, RandomForestClassifier):

        explainer = shap.TreeExplainer(
            model,
            data=masker,
            feature_perturbation="interventional",
            model_output="probability"
        )

        explanation = explainer(
            z, check_additivity=False
        )

        weights = np.asarray(
            explanation.values
        )[0, :, positive_index]

        base = float(
            np.asarray(
                explanation.base_values
            )[0, positive_index]
        )

        if not valid(base, weights):
            import warnings

            warnings.warn(
                "TreeSHAP local accuracy check failed. "
                "Using Exact SHAP fallback.",
                RuntimeWarning
            )

            base, weights = exact_values()

    else:
        base, weights = exact_values()

    if not valid(base, weights):
        raise ValueError(
            "SHAP local accuracy check failed "
            "after Exact SHAP calculation"
        )

    return base, weights



def _lime_values(z, reference, names, predict, num_samples):
    from lime.lime_tabular import LimeTabularExplainer
    explainer = LimeTabularExplainer(reference, feature_names=names,
        class_names=['Not Podium', 'Podium'],
        categorical_features=[names.index('gap_to_pole_pct_missing'), names.index('is_home_race')],
        mode='classification', discretize_continuous=True, random_state=SEED)
    def predict_two(matrix):
        p = predict(matrix)
        return np.column_stack([1-p, p])
    result = explainer.explain_instance(z[0], predict_two, labels=(1,), num_features=len(names), num_samples=num_samples)
    rules = [{'rule': str(rule), 'weight': float(weight)} for rule, weight in result.as_list(label=1)]
    score = float(result.score)
    local = float(np.asarray(result.local_pred).reshape(-1)[0])
    if not np.isfinite([score, local, *[r['weight'] for r in rules]]).all():
        raise ValueError('Nonfinite LIME result')
    return rules, score, local


def _plot(contributions, rules, probability, base, score):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 7), layout='constrained')
    ax, bx = fig.subplots(2, 1)
    ordered = sorted(contributions, key=lambda c: abs(c.contribution))
    w = [100*c.contribution for c in ordered]
    ax.barh([c.feature for c in ordered], w, color=['#238b75' if x >= 0 else '#c44e52' for x in w])
    ax.axvline(0, color='gray', linewidth=.8)
    ax.set_xlabel('SHAP contribution (percentage points)')
    ax.set_title(f'Podium probability {probability:.1%} | SHAP baseline {base:.1%}')
    ordered_rules = sorted(rules, key=lambda r: abs(r['weight']))
    w = [100*r['weight'] for r in ordered_rules]
    bx.barh([r['rule'] for r in ordered_rules], w, color=['#238b75' if x >= 0 else '#c44e52' for x in w])
    bx.axvline(0, color='gray', linewidth=.8)
    bx.set_xlabel('LIME local surrogate weight (percentage points)')
    bx.set_title(f'LIME local fit R² = {score:.3f} (not additive to SHAP)')
    return fig


def explain_podium(values, *, model=None, preprocessor=None, reference=None, num_samples=5000):
    """Explain one prediction. Optional injected artifacts are for tests only."""
    if (model is None) != (preprocessor is None):
        raise ValueError('Supply both model and preprocessor, or neither')
    if model is None:
        model, preprocessor = load_model_artifacts()
    if reference is None:
        reference = load_reference()
    if len(reference) < 200 or list(reference.columns) != FEATURE_NAMES:
        raise ValueError('Expected >=200 original training rows in exact feature order')
    if num_samples < 100:
        raise ValueError('LIME requires at least 100 perturbations')
    frame, _ = build_features(values)
    z, ref = _matrix(preprocessor, frame), _matrix(preprocessor, reference)
    names = _names(preprocessor)
    if z.shape[1] != len(names) or ref.shape[1] != len(names):
        raise ValueError('Transformed feature dimension mismatch')
    predict, idx = _probability_function(model)
    p = float(predict(z)[0])
    base, weights = _shap_values(model, z, ref, idx, predict)
    contributions = _merge_contributions(names, weights, frame.iloc[0])
    rules, score, local = _lime_values(z, ref, names, predict, num_samples)
    return LocalExplanation(p, base, contributions, rules, score, local,
                            _plot(contributions, rules, p, base, score))


def predict_with_explanations(driver, race, values, context, *, threshold=.5, actual_finish=None):
    """Returns (shared PredictionBundle, LocalExplanation); no schema changes."""
    from prediction.predictor import predict_podium
    inference = predict_podium(values, threshold)
    findings = load_global_findings()
    explanation = explain_podium(values)
    if not np.isclose(inference['probability'], explanation.probability, atol=1e-8, rtol=0):
        raise ValueError('Prediction and explanation disagree')
    bundle = assemble_prediction_bundle(driver, race, values, inference, context,
        shap_contributions=explanation.contributions, global_shap_findings=findings,
        explanation_plot=explanation.plot, actual_finish=actual_finish)
    return bundle, explanation
