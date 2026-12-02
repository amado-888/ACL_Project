# Pre-race feature list, types, valid ranges, defaults & UI help text

from shared.schemas import FeatureSpec


FEATURE_SPECS = [
    FeatureSpec(
        name="grid",
        label="Starting Grid Position",
        dtype="int",
        min_val=1,
        max_val=34,
        default=None,
        help_text="Driver's starting position before the race. Use 20 for a pit-lane grid code of 0, as in MS1."
    ),
    FeatureSpec(
        name="gap_to_pole_pct",
        label="Qualifying Gap to Pole",
        dtype="float",
        min_val=0,
        max_val=100,
        default=None,
        unit="%",
        help_text="Percentage lap-time difference from pole position. None means no recorded qualifying time; the frozen MS1 imputer handles it."
    ),
    FeatureSpec(
        name="driver_age",
        label="Driver Age",
        dtype="float",
        min_val=17,
        max_val=60,
        default=None,
        unit="years"
    ),
    FeatureSpec(
        name="is_home_race",
        label="Home Grand Prix",
        dtype="int",
        min_val=0,
        max_val=1,
        default=None
    ),
    FeatureSpec(
        name="prev_driver_points",
        label="Previous Driver Points",
        dtype="float",
        min_val=0,
        max_val=700,
        default=0
    ),
    FeatureSpec(
        name="prev_constructor_points",
        label="Previous Constructor Points",
        dtype="float",
        min_val=0,
        max_val=1300,
        default=0
    ),
    FeatureSpec(
        name="prev_driver_wins",
        label="Previous Driver Wins",
        dtype="int",
        min_val=0,
        max_val=24,
        default=0
    ),
    FeatureSpec(
        name="prev_constructor_wins",
        label="Previous Constructor Wins",
        dtype="int",
        min_val=0,
        max_val=24,
        default=0
    )
]


FEATURE_NAMES = [
    "grid",
    "gap_to_pole_pct",
    "prev_driver_points",
    "prev_constructor_points",
    "prev_driver_wins",
    "prev_constructor_wins",
    "driver_age",
    "is_home_race"
]

# Keep feature specifications in the original MS1 order
FEATURE_SPECS = sorted(
    FEATURE_SPECS,
    key=lambda feature: FEATURE_NAMES.index(feature.name)
)



def get_feature_specs():
    return FEATURE_SPECS.copy()
