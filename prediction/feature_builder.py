# Leakage-safe pre-race feature computation from M1 CSVs

import pandas as pd
import numpy as np

from prediction.feature_specs import FEATURE_NAMES, FEATURE_SPECS


def build_features(values: dict, *, strict_standings: bool = False, manual: bool = False):
    feature_values = {}
    defaulted_fields = []

    for spec in FEATURE_SPECS:
        value = values.get(spec.name)

        if value is None:
            if manual:
                raise ValueError(f"Required manual feature missing: {spec.name}")
            if strict_standings and spec.name.startswith("prev_"):
                raise ValueError(f"Confirmed standings required: {spec.name}")
            if spec.name == "gap_to_pole_pct":
                feature_values[spec.name] = np.nan
                defaulted_fields.append(spec.name)
                continue

            if spec.default is None:
                raise ValueError(
                    f"Required feature missing: {spec.name}"
                )

            value = spec.default
            defaulted_fields.append(spec.name)

        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid value for {spec.name}")

        if not np.isfinite(value):
            raise ValueError(f"Invalid value for {spec.name}")

        if spec.dtype == "int":
            if not value.is_integer():
                raise ValueError(
                    f"{spec.name} must be an integer"
                )
            value = int(value)

        if spec.min_val is not None and value < spec.min_val:
            raise ValueError(
                f"{spec.name} must be at least {spec.min_val}"
            )

        if spec.max_val is not None and value > spec.max_val:
            raise ValueError(
                f"{spec.name} must not exceed {spec.max_val}"
            )

        feature_values[spec.name] = value

    dataframe = pd.DataFrame(
        [feature_values],
        columns=FEATURE_NAMES
    )

    return dataframe, defaulted_fields
