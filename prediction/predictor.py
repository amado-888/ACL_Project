# Loads saved M1 model & preprocessor, outputs prob + class

from pathlib import Path
from functools import lru_cache
import numpy as np
from prediction.feature_builder import build_features

import joblib


MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

MODEL_PATH = MODEL_DIR / "podium_model.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"


def validate_artifact(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Required model artifact not found: {path.name}"
        )

    if path.stat().st_size == 0:
        raise ValueError(
            f"Model artifact is empty: {path.name}"
        )


@lru_cache(maxsize=1)
def load_model_artifacts():
    validate_artifact(MODEL_PATH)
    validate_artifact(PREPROCESSOR_PATH)

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    return model, preprocessor


def predict_podium(values: dict, threshold: float = 0.5):

    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1")

    features, defaulted_fields = build_features(values)

    model, preprocessor = load_model_artifacts()

    transformed = preprocessor.transform(features)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "Model does not support predict_proba"
        )

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("Podium class not found")

    podium_index = classes.index(1)

    probability = float(
        model.predict_proba(transformed)[0][podium_index]
    )

    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Invalid prediction probability")

    predicted_class = int(probability >= threshold)

    return {
        "probability": probability,
        "threshold": threshold,
        "predicted_class": predicted_class,
        "defaulted_fields": defaulted_fields
    }

