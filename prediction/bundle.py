"""Map inference + separately generated explanations to the shared contract."""
import math
from shared.schemas import PredictionBundle, FeatureContribution
from prediction.feature_builder import build_features


def context_facts(context):
    labels = {"driver_history": "Career before target race", "circuit_history": "Circuit before target race",
              "recent_form": "Last up to five previous entries", "constructor_history": "Constructor season before target race"}
    return [f"{labels[key]}: " + (", ".join(f"{k}={v}" for k,v in row.items() if v is not None)
            if row else "no historical records") for key,row in context.items() if key in labels]


def assemble_prediction_bundle(driver, race, values, inference, context, *,
                               shap_contributions=(), global_shap_findings=(),
                               explanation_plot=None, actual_finish=None):
    """No fabricated contributions: supply real SHAP output when available.

    With no explanation inputs, this creates an inference-only bundle, not a
    completed explainable prediction. LIME must be reported separately.
    """
    frame, defaults = build_features(values)
    clean = {k: (None if math.isnan(float(frame.iloc[0][k])) else float(frame.iloc[0][k]))
             for k in frame.columns}
    probability = float(inference["probability"])
    threshold = float(inference["threshold"])
    if not math.isfinite(probability) or not 0 <= probability <= 1 or not 0 < threshold < 1:
        raise ValueError("Invalid inference probability or threshold")
    if inference["predicted_class"] != int(probability >= threshold):
        raise ValueError("Inconsistent predicted class")
    positive = sorted((c for c in shap_contributions if c.contribution > 0), key=lambda c: -c.contribution)
    negative = sorted((c for c in shap_contributions if c.contribution < 0), key=lambda c: c.contribution)
    return PredictionBundle(driver=driver, race=race, feature_values=clean,
        probability=probability, threshold=threshold,
        predicted_class="Podium" if probability >= threshold else "Not Podium",
        defaulted_fields=list(dict.fromkeys(defaults + list(inference.get("defaulted_fields", [])))),
        actual_finish=actual_finish, positive_contributions=positive, negative_contributions=negative,
        global_shap_findings=list(global_shap_findings), pre_race_kg_facts=context_facts(context),
        explanation_plot=explanation_plot)
