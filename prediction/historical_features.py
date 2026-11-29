"""Historical (post-qualifying, pre-race) MS1 input reconstruction.

The MS2 CSVs are a provisional source; verify against the original MS1 tables.
Never use the target result's points, finish, status or laps as features.
"""
from pathlib import Path
import pandas as pd
import numpy as np
from prediction.feature_specs import FEATURE_NAMES
from prediction.feature_builder import build_features

ROOT = Path(__file__).resolve().parents[1]
NATIONALITY = {
    'British': 'UK', 'German': 'Germany', 'East German': 'Germany',
    'Spanish': 'Spain', 'Japanese': 'Japan', 'French': 'France',
    'Brazilian': 'Brazil', 'Italian': 'Italy', 'Australian': 'Australia',
    'Austrian': 'Austria', 'American': 'USA', 'Dutch': 'Netherlands',
    'Portuguese': 'Portugal', 'Canadian': 'Canada', 'Indian': 'India',
    'Hungarian': 'Hungary', 'Argentine': 'Argentina', 'Argentinian ': 'Argentina',
    'Malaysian': 'Malaysia', 'Swiss': 'Switzerland', 'Belgian': 'Belgium',
    'Monegasque': 'Monaco', 'Swedish': 'Sweden', 'Mexican': 'Mexico',
    'South African': 'South Africa', 'Russian': 'Russia', 'Chinese': 'China',
    'American-Italian': 'USA', 'Argentine-Italian': 'Argentina'
}


def read_table(root, name):
    return pd.read_csv(Path(root) / f"{name}.csv", na_values=[r"\N"])


def one_row(frame, label):
    if len(frame) != 1:
        raise ValueError(f"Expected exactly one {label}; found {len(frame)}")
    return frame.iloc[0]


def seconds(value):
    if pd.isna(value):
        return np.nan
    try:
        parts = [float(x) for x in str(value).lstrip("+").strip().split(":")]
        if 1 <= len(parts) <= 3:
            return sum(x * 60 ** i for i, x in enumerate(reversed(parts)))
    except ValueError:
        pass
    return np.nan


def previous_standings(root, races, target, kind, entity_id):
    """Reproduce MS1's shift(1) within entity-season, not a GP-points sum."""
    if int(target['round']) == 1:
        return 0.0, 0
    root = Path(root)
    path = root / f"{kind}_standings.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} required for non-opening rounds; do not substitute GP points")
    key = f"{kind}Id"
    standings = read_table(root, f"{kind}_standings")
    standings = standings.loc[standings[key].eq(entity_id), ["raceId", "points", "wins"]]
    standings = standings.merge(races[["raceId", "year", "round", "date"]], on="raceId", validate="many_to_one")
    standings = standings[standings.year.eq(target.year)].sort_values("round")
    if standings["round"].duplicated().any():
        raise ValueError(f"Duplicate {kind} standings round")
    if not standings.raceId.eq(target.raceId).any():
        # Original MS1 left-merge fills absent standings with zero, but for
        # inference an absent source row should be surfaced, not silently guessed.
        raise ValueError(f"Missing target alignment row in {kind} standings")
    prior = standings[standings["round"].lt(target["round"])]
    if prior.empty:
        return 0.0, 0
    row = prior.iloc[-1]
    if not pd.Timestamp(row.date) < pd.Timestamp(target.date):
        raise ValueError("Standings round/date order conflict")
    if pd.isna(row.points) or pd.isna(row.wins):
        raise ValueError("Missing historical standings values")
    return float(row.points), int(row.wins)


def historical_inputs(driver_id, race_id, data_dir=ROOT):
    """Return original eight raw features plus identity metadata, no label.

    Uses only grid/team identity from historical results (known at race start).
    Refuses ambiguous shared-drive records rather than deduplicating by outcome.
    """
    root = Path(data_dir)
    races = read_table(root, "races")
    target = one_row(races[races.raceId.eq(race_id)], "race")
    drivers = read_table(root, "drivers")
    driver = one_row(drivers[drivers.driverId.eq(driver_id)], "driver")
    circuits = read_table(root, "circuits")
    circuit = one_row(circuits[circuits.circuitId.eq(target.circuitId)], "circuit")
    entries = pd.read_csv(root / "results.csv", usecols=["raceId", "driverId", "constructorId", "grid"], na_values=[r"\N"])
    entry = one_row(entries[entries.raceId.eq(race_id) & entries.driverId.eq(driver_id)], "historical grid entry")
    team = int(entry.constructorId)
    quali = read_table(root, "qualifying")
    quali = quali[quali.raceId.eq(race_id)].copy()
    laps = quali[["q1", "q2", "q3"]].apply(lambda col: col.map(seconds)).min(axis=1)
    selected = laps[quali.driverId.eq(driver_id)]
    if len(selected) > 1:
        raise ValueError("Ambiguous qualifying entry")
    gap = None
    if len(selected) and pd.notna(selected.iloc[0]) and pd.notna(laps.min()) and laps.min() > 0:
        raw_gap = float((selected.iloc[0] / laps.min() - 1.0) * 100)
        if 0 <= raw_gap <= 100:
            gap = raw_gap
    dp, dw = previous_standings(root, races, target, "driver", driver_id)
    cp, cw = previous_standings(root, races, target, "constructor", team)
    # MS1 used pandas mixed date parsing, with month-first as default.
    age = round((pd.Timestamp(target.date) - pd.to_datetime(driver.dob)).days / 365.25, 1)
    country = "USA" if circuit.country == "United States" else circuit.country
    home = int(NATIONALITY.get(driver.nationality) == country and pd.notna(country))
    grid = int(entry.grid)
    raw = dict(grid=20 if grid == 0 else grid, gap_to_pole_pct=gap,
               prev_driver_points=dp, prev_constructor_points=cp,
               prev_driver_wins=dw, prev_constructor_wins=cw,
               driver_age=age, is_home_race=home)
    frame, defaults = build_features(raw, strict_standings=True)
    assert list(frame.columns) == FEATURE_NAMES
    return {"driver_id": int(driver_id), "race_id": int(race_id), "constructor_id": team,
            "driver": f"{driver.forename} {driver.surname}", "race": f"{int(target.year)} {target['name']}",
            "feature_values": raw, "defaulted_fields": defaults}


def historical_outcome(driver_id, race_id, data_dir=ROOT):
    """Separate evaluation label lookup. Call after prediction, never for inputs."""
    rows = pd.read_csv(Path(data_dir) / "results.csv", usecols=["raceId", "driverId", "positionOrder"])
    row = one_row(rows[rows.raceId.eq(race_id) & rows.driverId.eq(driver_id)], "historical outcome")
    finish = int(row.positionOrder)
    return {"actual_finish": finish, "actual_class": int(finish <= 3)}
