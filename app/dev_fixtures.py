# TEMPORARY dev stand-ins (Member 4). Delete once the real modules are wired in.
"""
Hand-made sample data so the UI can be built and checked before the other
members' modules exist. Nothing here is real model output or real KG data.

`app/backend.py` uses these ONLY when the real function is missing, and the UI
labels every result that came from here as "DEV STUB".

To remove: delete this file and the `dev_fixtures` imports in app/backend.py.
"""

from __future__ import annotations

from typing import Any, Optional

from shared.intents import Intent
from shared.schemas import (
    ExplanationResponse,
    ExtractedEntities,
    FeatureContribution,
    FeatureSpec,
    GraphData,
    PredictionBundle,
    RetrievalResult,
)

DEV_MODELS = ["dev-stub-model-a", "dev-stub-model-b"]


# ---------------------------------------------------------------------------
# Retrieval samples (shapes follow shared/schemas.py and the Milestone 2 schema)
# ---------------------------------------------------------------------------

def _graph_sample(entities: ExtractedEntities) -> RetrievalResult:
    """Graph-shaped result: a driver's wins at a circuit (Result -> Race -> Circuit)."""
    driver = (entities.drivers or [{"driverId": 1, "name": "Lewis Hamilton"}])[0]
    circuit = (entities.circuits or [{"circuitId": 9, "name": "Silverstone Circuit"}])[0]
    wins = [(2008, 24120, 1001), (2014, 22100, 1002), (2015, 22400, 1003)]

    nodes = [
        {"id": f"d_{driver['driverId']}", "label": "Driver", "name": driver["name"]},
        {"id": f"c_{circuit['circuitId']}", "label": "Circuit", "name": circuit["name"]},
    ]
    edges, statements, rows = [], [], []
    for year, res_id, race_id in wins:
        nodes += [
            {"id": f"res_{res_id}", "label": "Result", "name": f"P1 ({year})"},
            {"id": f"r_{race_id}", "label": "Race", "name": f"{year} British Grand Prix"},
            {"id": f"s_{year}", "label": "Season", "name": str(year)},
        ]
        edges += [
            {"source": f"res_{res_id}", "target": f"d_{driver['driverId']}", "type": "BY_DRIVER"},
            {"source": f"res_{res_id}", "target": f"r_{race_id}", "type": "FOR_RACE"},
            {"source": f"r_{race_id}", "target": f"c_{circuit['circuitId']}", "type": "AT_CIRCUIT"},
            {"source": f"r_{race_id}", "target": f"s_{year}", "type": "IN_SEASON"},
        ]
        statements += [
            f"(Result:{res_id})-[:BY_DRIVER]->(Driver:{driver['name']})",
            f"(Result:{res_id})-[:FOR_RACE]->(Race:{year} British Grand Prix)",
            f"(Race:{year} British Grand Prix)-[:AT_CIRCUIT]->(Circuit:{circuit['name']})",
            f"(Race:{year} British Grand Prix)-[:IN_SEASON]->(Season:{year})",
        ]
        rows.append({"Driver": driver["name"], "Race": f"{year} British Grand Prix", "Position": 1})

    return RetrievalResult(
        intent=Intent.DRIVER_PERFORMANCE,
        template_name="DEV_STUB_driver_wins_at_circuit",
        cypher=(
            "MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)"
            "-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})\n"
            "MATCH (r)-[:IN_SEASON]->(s:Season)\n"
            "WHERE res.position = 1\n"
            "RETURN d.forename + ' ' + d.surname AS Driver, r.name AS Race, res.position AS Position\n"
            "LIMIT 25"
        ),
        params={"driverId": driver["driverId"], "circuitId": circuit["circuitId"]},
        rows=rows,
        is_graph=True,
        scope_note="DEV STUB data. Grand Prix results only (excludes sprint races).",
        graph_data=GraphData(nodes=nodes, edges=edges, statements=statements),
    )


def _scalar_sample(intent: Intent, entities: ExtractedEntities) -> RetrievalResult:
    """Aggregate result (no nodes/edges): a single row of numbers."""
    who = (entities.drivers or entities.constructors or [{"name": "Lewis Hamilton"}])[0]["name"]
    season = entities.season or 2020
    return RetrievalResult(
        intent=intent,
        template_name="DEV_STUB_season_summary",
        cypher=(
            "MATCH (s:Season {year: $season})<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)"
            "-[:BY_DRIVER]->(d:Driver {driverId: $driverId})\n"
            "RETURN d.forename + ' ' + d.surname AS Driver, SUM(res.points) AS Points, "
            "SUM(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS Wins"
        ),
        params={"season": season, "driverId": 1},
        rows=[{"Driver": who, "Season": season, "Points": 347.0, "Wins": 11}],
        is_graph=False,
        scope_note=f"DEV STUB data. Grand Prix results only (excludes sprint races), season {season}.",
    )


def _empty_sample(intent: Intent) -> RetrievalResult:
    return RetrievalResult(
        intent=intent,
        template_name="DEV_STUB_empty",
        cypher="MATCH (p:PitStop)-[:FOR_RACE]->(r:Race {raceId: $raceId}) RETURN p LIMIT 5",
        params={"raceId": None},
        rows=[],
        is_empty=True,
    )


def sample_retrieval(intent: Intent, entities: ExtractedEntities) -> RetrievalResult:
    """Pick a sample shape from the entities so every UI path can be exercised:
    circuit named -> graph, pit-stop intent -> empty, otherwise -> scalar."""
    if intent == Intent.PIT_STOPS_AND_STRATEGY:
        return _empty_sample(intent)
    if entities.circuits:
        return _graph_sample(entities)
    return _scalar_sample(intent, entities)


# ---------------------------------------------------------------------------
# Prediction samples (feature names from the Milestone 1 notebook; ranges are
# PLACEHOLDERS until Member 2's prediction/feature_specs.py exists)
# ---------------------------------------------------------------------------

DEV_FEATURE_SPECS: list[FeatureSpec] = [
    FeatureSpec("grid", "Starting grid position", "int", 0, 26, default=10, unit="position",
                help_text="Where the driver starts the race. 0 = pit-lane start."),
    FeatureSpec("gap_to_pole_pct", "Qualifying gap to pole", "float", 0.0, 100.0, default=1.5, unit="%",
                help_text="How much slower the driver's best qualifying lap was than pole, in percent. 0 = pole."),
    FeatureSpec("prev_driver_points", "Driver points before this race", "float", 0.0, 600.0, default=20.0,
                unit="points", help_text="Championship points the driver had scored this season before the race."),
    FeatureSpec("prev_constructor_points", "Team points before this race", "float", 0.0, 900.0, default=40.0,
                unit="points", help_text="Championship points the team had scored this season before the race."),
    FeatureSpec("prev_driver_wins", "Driver wins before this race", "int", 0, 25, default=0, unit="wins",
                help_text="Race wins for the driver this season before the race."),
    FeatureSpec("prev_constructor_wins", "Team wins before this race", "int", 0, 25, default=0, unit="wins",
                help_text="Race wins for the team this season before the race."),
    FeatureSpec("driver_age", "Driver age on race day", "float", 17.0, 60.0, default=27.0, unit="years",
                help_text="Driver's age in years on the day of the race."),
    FeatureSpec("is_home_race", "Home race", "category", default=0, options=[0, 1],
                help_text="1 if the race is in the driver's home country, otherwise 0."),
]


def sample_bundle(features: dict[str, Any], defaulted: list[str], driver: str, race: str) -> PredictionBundle:
    """A fake prediction with a fake bar chart. Clearly not the real model."""
    import matplotlib.pyplot as plt

    grid = features.get("grid", 10) or 10
    prob = max(0.02, min(0.95, 0.9 - 0.06 * grid))
    contribs = [
        FeatureContribution("grid", grid, round(0.25 - 0.03 * grid, 3)),
        FeatureContribution("prev_constructor_points", features.get("prev_constructor_points"), 0.08),
        FeatureContribution("gap_to_pole_pct", features.get("gap_to_pole_pct"), -0.05),
        FeatureContribution("driver_age", features.get("driver_age"), -0.01),
    ]
    pos = sorted([c for c in contribs if c.contribution > 0], key=lambda c: -c.contribution)
    neg = sorted([c for c in contribs if c.contribution <= 0], key=lambda c: c.contribution)

    fig, ax = plt.subplots(figsize=(6, 3))
    ordered = sorted(contribs, key=lambda c: c.contribution)
    ax.barh([c.feature for c in ordered], [c.contribution for c in ordered],
            color=["#2a9d8f" if c.contribution > 0 else "#e76f51" for c in ordered])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("DEV STUB – fake contributions", fontsize=10)
    fig.tight_layout()

    return PredictionBundle(
        driver=driver or "Unknown driver",
        race=race or "Unknown race",
        feature_values=features,
        probability=round(prob, 3),
        threshold=0.45,
        predicted_class="Podium" if prob >= 0.45 else "Not Podium",
        defaulted_fields=defaulted,
        actual_finish=None,
        positive_contributions=pos,
        negative_contributions=neg,
        global_shap_findings=["grid", "prev_constructor_points", "gap_to_pole_pct"],
        pre_race_kg_facts=["DEV STUB: no knowledge-graph facts yet."],
        explanation_plot=fig,
    )


def sample_explanation(bundle: PredictionBundle, model_id: str, fallback_text: str) -> ExplanationResponse:
    return ExplanationResponse(
        model_id=model_id,
        prompt="(DEV STUB: no prompt, the LLM layer is not wired in yet)",
        explanation=fallback_text,
        error="API connection error",
    )
