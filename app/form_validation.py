# Validation of the manual pre-race feature input (Member 4)
"""
Checks every value against its FeatureSpec (from prediction/feature_specs.py):
missing -> refused, wrong type -> refused, outside [min, max] -> refused,
category not in options -> refused. If anything is refused the form shows the
messages and NO probability is computed.
"""

from __future__ import annotations

import math
from typing import Any

from shared.schemas import FeatureSpec


def _fmt(x: Any) -> str:
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x)


def range_text(spec: FeatureSpec) -> str:
    """Human-readable valid range, e.g. '0–26 position'."""
    if spec.dtype == "category":
        return "one of " + ", ".join(_fmt(o) for o in spec.options)
    lo = _fmt(spec.min_val) if spec.min_val is not None else "−∞"
    hi = _fmt(spec.max_val) if spec.max_val is not None else "∞"
    return f"{lo}–{hi}" + (f" {spec.unit}" if spec.unit else "")


def validate_features(
    values: dict[str, Any], specs: list[FeatureSpec]
) -> tuple[dict[str, Any], dict[str, str]]:
    """
    Returns (clean_values, errors). `errors` maps feature name -> message.
    `clean_values` is only complete when `errors` is empty.
    """
    clean: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for spec in specs:
        raw = values.get(spec.name)
        label = spec.label

        if raw is None or (isinstance(raw, str) and not raw.strip()) or (
            isinstance(raw, float) and math.isnan(raw)
        ):
            errors[spec.name] = f"{label} is missing. Enter a value ({range_text(spec)})."
            continue

        if spec.dtype == "category":
            if raw not in spec.options:
                errors[spec.name] = f"{label} must be {range_text(spec)} (got {_fmt(raw)})."
                continue
            clean[spec.name] = raw
            continue

        try:
            num = float(raw)
        except (TypeError, ValueError):
            errors[spec.name] = f"{label} must be a number (got {raw!r})."
            continue

        if spec.dtype == "int":
            if not num.is_integer():
                errors[spec.name] = f"{label} must be a whole number (got {_fmt(raw)})."
                continue
            num = int(num)

        too_low = spec.min_val is not None and num < spec.min_val
        too_high = spec.max_val is not None and num > spec.max_val
        if too_low or too_high:
            errors[spec.name] = f"{label} must be between {range_text(spec)} (got {_fmt(num)})."
            continue

        clean[spec.name] = num

    return clean, errors
