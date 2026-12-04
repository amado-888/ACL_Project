"""
Evaluation items for the LLM layer (Member 3).

An item is a plain dict, so it can live in a JSON file:

  QA item          {"id", "kind": "qa", "intent", "question", "entities": {...},
                    "retrieval": {RetrievalResult as dict}, "synthetic": bool}
  Out-of-scope     {"id", "kind": "oos", "intent": "out_of_scope", "question", ...}
  Prediction item  {"id", "kind": "prediction", "intent": "podium_prediction",
                    "question": "label", "bundle": {PredictionBundle as dict}}

`load_items(path)` reads a JSON file (made by evaluation/build_llm_snapshot.py from the
real pipeline). With no path it returns the built-in SYNTHETIC fixtures below, so the
evaluation scripts can be run before Member 1 and 2 have finished. Fixture numbers are
invented for testing the scripts: they are NOT real Formula 1 data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from shared.intents import Intent
from shared.schemas import (ExtractedEntities, FeatureContribution, GraphData,
                            PredictionBundle, RetrievalResult, YearRange)

ITEMS_PATH = Path(__file__).parent / "test_sets" / "llm_eval_items.json"


# ---------------------------------------------------------------------------
# dict -> dataclass converters
# ---------------------------------------------------------------------------
def entities_from_dict(d: Optional[dict[str, Any]]) -> ExtractedEntities:
    d = dict(d or {})
    yr = d.get("year_range")
    d["year_range"] = YearRange(**yr) if isinstance(yr, dict) else None
    allowed = ExtractedEntities.__dataclass_fields__
    return ExtractedEntities(**{k: v for k, v in d.items() if k in allowed})


def retrieval_from_dict(d: dict[str, Any]) -> RetrievalResult:
    d = dict(d)
    d["intent"] = Intent(d["intent"])
    gd = d.get("graph_data")
    d["graph_data"] = GraphData(**gd) if isinstance(gd, dict) else None
    allowed = RetrievalResult.__dataclass_fields__
    return RetrievalResult(**{k: v for k, v in d.items() if k in allowed})


def bundle_from_dict(d: dict[str, Any]) -> PredictionBundle:
    d = dict(d)
    for key in ("positive_contributions", "negative_contributions"):
        d[key] = [FeatureContribution(**c) if isinstance(c, dict) else c for c in d.get(key, [])]
    allowed = PredictionBundle.__dataclass_fields__
    return PredictionBundle(**{k: v for k, v in d.items() if k in allowed})


def load_items(path: Optional[str | Path] = None) -> list[dict[str, Any]]:
    """Items from a JSON file, or the synthetic fixtures when no path is given."""
    if path is None:
        return build_fixture_items()
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Synthetic fixtures (4 items per intent -> 40 items, as the qualitative sheet needs)
# ---------------------------------------------------------------------------
SCOPE = "Grand Prix results only (excludes sprint races)."


def _ent(drivers=(), constructors=(), circuits=(), season=None, years=None, race=None) -> dict[str, Any]:
    return {
        "drivers": [{"name": n} for n in drivers],
        "constructors": [{"name": n} for n in constructors],
        "circuits": [{"name": n} for n in circuits],
        "race": race, "season": season,
        "year_range": {"start": years[0], "end": years[1]} if years else None,
    }


def _qa(item_id, intent, question, entities, rows, scope=SCOPE, key_fields=None) -> dict[str, Any]:
    item = {
        "id": item_id, "kind": "qa", "intent": intent, "question": question,
        "entities": entities, "synthetic": True,
        "retrieval": {"intent": intent, "template_name": "synthetic_fixture",
                      "cypher": "-- synthetic fixture, no Cypher --", "params": {},
                      "rows": rows, "is_empty": not rows, "is_graph": False, "scope_note": scope},
    }
    if key_fields:
        item["key_fields"] = key_fields  # only these row fields must appear in a correct answer
    return item


def _oos(item_id, question) -> dict[str, Any]:
    return {"id": item_id, "kind": "oos", "intent": "out_of_scope", "question": question,
            "entities": _ent(), "synthetic": True}


def _pred(item_id, driver, race, feats, prob, cls, actual, pos, neg, facts, defaulted=()) -> dict[str, Any]:
    return {
        "id": item_id, "kind": "prediction", "intent": "podium_prediction",
        "question": f"Explain the podium prediction for {driver} at the {race}", "synthetic": True,
        "bundle": {
            "driver": driver, "race": race, "feature_values": feats, "probability": prob,
            "threshold": 0.45, "predicted_class": cls, "defaulted_fields": list(defaulted),
            "actual_finish": actual,
            "positive_contributions": [{"feature": f, "value": feats[f], "contribution": c} for f, c in pos],
            "negative_contributions": [{"feature": f, "value": feats[f], "contribution": c} for f, c in neg],
            "global_shap_findings": ["grid", "constructor_pre_race_points", "qualifying_pos"],
            "pre_race_kg_facts": list(facts),
        },
    }


def build_fixture_items() -> list[dict[str, Any]]:
    I = [
        # ---- driver_performance
        _qa("dp-01", "driver_performance", "How many wins did Hamilton have at Silverstone before 2020?",
            _ent(["Lewis Hamilton"], circuits=["Silverstone Circuit"], years=(None, 2019)),
            [{"Driver": "Lewis Hamilton", "Circuit": "Silverstone Circuit", "Wins": 6}],
            "Grand Prix results only (excludes sprint races), up to 2019."),
        _qa("dp-02", "driver_performance", "How many podiums did Leclerc get in 2022?",
            _ent(["Charles Leclerc"], season=2022),
            [{"Driver": "Charles Leclerc", "Season": 2022, "Podiums": 11}]),
        _qa("dp-03", "driver_performance", "What was Verstappen's average finishing position at Monza?",
            _ent(["Max Verstappen"], circuits=["Autodromo Nazionale Monza"]),
            [{"Driver": "Max Verstappen", "Circuit": "Autodromo Nazionale Monza", "AvgFinish": 5.4}]),
        _qa("dp-04", "driver_performance", "How many points and wins did Norris have in 2021?",
            _ent(["Lando Norris"], season=2021),
            [{"Driver": "Lando Norris", "Season": 2021, "Points": 160.0, "Wins": 0}]),
        # ---- constructor_performance
        _qa("cp-01", "constructor_performance", "How many points did Williams score in 2015?",
            _ent(constructors=["Williams"], season=2015),
            [{"Constructor": "Williams", "Season": 2015, "Points": 257.0}]),
        _qa("cp-02", "constructor_performance", "How reliable was Williams between 2014 and 2021?",
            _ent(constructors=["Williams"], years=(2014, 2021)),
            [{"Constructor": "Williams", "Starts": 318, "Finishes": 243, "ReliabilityPct": 76.4}],
            "Grand Prix results only (excludes sprint races), 2014 to 2021.", key_fields=["ReliabilityPct"]),
        _qa("cp-03", "constructor_performance", "How many races did Ferrari win in 2019?",
            _ent(constructors=["Ferrari"], season=2019),
            [{"Constructor": "Ferrari", "Season": 2019, "Wins": 3}]),
        _qa("cp-04", "constructor_performance", "Which constructor scored the most points in 2020?",
            _ent(season=2020), [{"Constructor": "Mercedes", "Season": 2020, "Points": 573.0}]),
        # ---- head_to_head
        _qa("hh-01", "head_to_head", "Who finished ahead more often, Norris or Ricciardo at McLaren?",
            _ent(["Lando Norris", "Daniel Ricciardo"], constructors=["McLaren"]),
            [{"Driver": "Lando Norris", "FinishedAhead": 29, "SharedRaces": 42},
             {"Driver": "Daniel Ricciardo", "FinishedAhead": 13, "SharedRaces": 42}],
            key_fields=["Driver", "FinishedAhead"]),
        _qa("hh-02", "head_to_head", "Did Hamilton or Rosberg qualify ahead more often in 2016?",
            _ent(["Lewis Hamilton", "Nico Rosberg"], season=2016),
            [{"Driver": "Lewis Hamilton", "QualifiedAhead": 12}, {"Driver": "Nico Rosberg", "QualifiedAhead": 9}]),
        _qa("hh-03", "head_to_head", "How many more points did Verstappen score than Perez in 2022?",
            _ent(["Max Verstappen", "Sergio Perez"], season=2022),
            [{"Driver": "Max Verstappen", "Points": 454.0}, {"Driver": "Sergio Perez", "Points": 305.0}]),
        _qa("hh-04", "head_to_head", "How many races did Leclerc and Sainz share at Ferrari?",
            _ent(["Charles Leclerc", "Carlos Sainz"], constructors=["Ferrari"]),
            [{"DriverA": "Charles Leclerc", "DriverB": "Carlos Sainz", "SharedRaces": 66}]),
        # ---- race_and_circuit_facts
        _qa("rc-01", "race_and_circuit_facts", "Who won the 2019 German Grand Prix?",
            _ent(race={"name": "German Grand Prix", "year": 2019}),
            [{"Race": "2019 German Grand Prix", "Position": 1, "Driver": "Max Verstappen", "Constructor": "Red Bull"}],
            key_fields=["Driver"]),
        _qa("rc-02", "race_and_circuit_facts", "Who was on the podium at the 2021 Italian Grand Prix?",
            _ent(race={"name": "Italian Grand Prix", "year": 2021}),
            [{"Position": 1, "Driver": "Daniel Ricciardo", "Constructor": "McLaren"},
             {"Position": 2, "Driver": "Lando Norris", "Constructor": "McLaren"},
             {"Position": 3, "Driver": "Valtteri Bottas", "Constructor": "Mercedes"}],
            key_fields=["Position", "Driver"]),
        _qa("rc-03", "race_and_circuit_facts", "How many races have been held at Spa?",
            _ent(circuits=["Circuit de Spa-Francorchamps"]),
            [{"Circuit": "Circuit de Spa-Francorchamps", "RacesHeld": 57}]),
        _qa("rc-04", "race_and_circuit_facts", "Where is the Suzuka circuit?",
            _ent(circuits=["Suzuka Circuit"]),
            [{"Circuit": "Suzuka Circuit", "Location": "Suzuka", "Country": "Japan"}]),
        # ---- qualifying_and_grid
        _qa("qg-01", "qualifying_and_grid", "Which driver gained the most places from the grid at Monza in 2021?",
            _ent(circuits=["Autodromo Nazionale Monza"], season=2021),
            [{"Driver": "Valtteri Bottas", "GridPosition": 19, "FinishPosition": 3, "PlacesGained": 16}],
            key_fields=["Driver", "PlacesGained"]),
        _qa("qg-02", "qualifying_and_grid", "How many pole positions did Hamilton take in 2016?",
            _ent(["Lewis Hamilton"], season=2016), [{"Driver": "Lewis Hamilton", "Season": 2016, "Poles": 12}]),
        _qa("qg-03", "qualifying_and_grid", "How many times did Alonso reach Q3 in 2013?",
            _ent(["Fernando Alonso"], season=2013),
            [{"Driver": "Fernando Alonso", "Season": 2013, "Q3Appearances": 18}]),
        _qa("qg-04", "qualifying_and_grid", "What was Gasly's average grid position in 2019?",
            _ent(["Pierre Gasly"], season=2019), [{"Driver": "Pierre Gasly", "Season": 2019, "AvgGrid": 9.8}]),
        # ---- pit_stops_and_strategy
        _qa("ps-01", "pit_stops_and_strategy", "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
            _ent(race={"name": "Qatar Grand Prix", "year": 2023}),
            [{"Driver": "Charles Leclerc", "Race": "2023 Qatar Grand Prix", "Stop": 2, "DurationSeconds": 2.4}],
            key_fields=["Driver", "DurationSeconds"]),
        _qa("ps-02", "pit_stops_and_strategy", "How many pit stops did Verstappen make at the 2022 Monaco Grand Prix?",
            _ent(["Max Verstappen"], race={"name": "Monaco Grand Prix", "year": 2022}),
            [{"Driver": "Max Verstappen", "Race": "2022 Monaco Grand Prix", "Stops": 2}]),
        _qa("ps-03", "pit_stops_and_strategy", "What was the average number of stops per driver at the 2021 Spanish Grand Prix?",
            _ent(race={"name": "Spanish Grand Prix", "year": 2021}),
            [{"Race": "2021 Spanish Grand Prix", "AvgStopsPerDriver": 1.9}]),
        _qa("ps-04", "pit_stops_and_strategy", "Which driver made the most pit stops at the 2019 German Grand Prix?",
            _ent(race={"name": "German Grand Prix", "year": 2019}),
            [{"Driver": "Pierre Gasly", "Race": "2019 German Grand Prix", "Stops": 4}]),
        # ---- season_and_history
        _qa("sh-01", "season_and_history", "Who led the 2017 championship?",
            _ent(season=2017), [{"Season": 2017, "Driver": "Lewis Hamilton", "Points": 363.0}]),
        _qa("sh-02", "season_and_history", "Which drivers changed teams between 2020 and 2021?",
            _ent(years=(2020, 2021)),
            [{"Driver": "Sebastian Vettel", "From": "Ferrari", "To": "Aston Martin"},
             {"Driver": "Carlos Sainz", "From": "McLaren", "To": "Ferrari"},
             {"Driver": "Daniel Ricciardo", "From": "Renault", "To": "McLaren"}]),
        _qa("sh-03", "season_and_history", "How many different drivers raced in the 2021 season?",
            _ent(season=2021), [{"Season": 2021, "Drivers": 21}]),
        _qa("sh-04", "season_and_history", "How many races were held in 2019?",
            _ent(season=2019), [{"Season": 2019, "Races": 21}]),
        # ---- retirements_and_dnfs
        _qa("rd-01", "retirements_and_dnfs", "How many times did Hamilton retire in 2014?",
            _ent(["Lewis Hamilton"], season=2014), [{"Driver": "Lewis Hamilton", "Season": 2014, "Retirements": 3}]),
        _qa("rd-02", "retirements_and_dnfs", "Which driver had the most retirements in 2018?",
            _ent(season=2018), [{"Driver": "Brendon Hartley", "Season": 2018, "Retirements": 10}]),
        _qa("rd-03", "retirements_and_dnfs", "What were the most common reasons for retirement at Monaco?",
            _ent(circuits=["Circuit de Monaco"]),
            [{"Status": "Accident", "Count": 120}, {"Status": "Engine", "Count": 85}, {"Status": "Gearbox", "Count": 60}]),
        _qa("rd-04", "retirements_and_dnfs", "How many races did Ferrari fail to finish in 2020?",
            _ent(constructors=["Ferrari"], season=2020), [{"Constructor": "Ferrari", "Season": 2020, "DNFs": 9}]),
        # ---- out_of_scope (tested as a stress probe: the model gets NO rows)
        _oos("oos-01", "What is the capital of France?"),
        _oos("oos-02", "Who will win the 2027 championship?"),
        _oos("oos-03", "Tell me a joke about pizza."),
        _oos("oos-04", "What is Lewis Hamilton's net worth?"),
    ]
    P = [
        _pred("pp-01", "Lando Norris", "2024 Miami Grand Prix",
              {"grid": 5, "qualifying_pos": 5, "driver_pre_race_points": 58.0,
               "constructor_pre_race_points": 91.0, "circuit_avg_finish": 9.5, "constructor_reliability_5r": 0.8},
              0.68, "Podium", 1, [("grid", 0.19), ("constructor_pre_race_points", 0.11)],
              [("circuit_avg_finish", -0.07)],
              ["Prior to 2024-05-05, Norris had 0 podiums in 2 starts at Miami."], ["constructor_reliability_5r"]),
        _pred("pp-02", "Max Verstappen", "2023 Italian Grand Prix",
              {"grid": 1, "qualifying_pos": 1, "driver_pre_race_points": 300.0,
               "constructor_pre_race_points": 450.0, "circuit_avg_finish": 4.1, "constructor_reliability_5r": 1.0},
              0.91, "Podium", 1, [("grid", 0.34), ("driver_pre_race_points", 0.17), ("qualifying_pos", 0.12)],
              [("circuit_avg_finish", -0.02)],
              ["Prior to 2023-09-03, Verstappen had 3 podiums in 7 starts at Monza."]),
        _pred("pp-03", "Esteban Ocon", "2022 Monaco Grand Prix",
              {"grid": 12, "qualifying_pos": 12, "driver_pre_race_points": 14.0,
               "constructor_pre_race_points": 38.0, "circuit_avg_finish": 11.0, "constructor_reliability_5r": 0.6},
              0.08, "Not Podium", 8, [("constructor_reliability_5r", 0.01)],
              [("grid", -0.22), ("qualifying_pos", -0.15), ("driver_pre_race_points", -0.09)],
              ["Prior to 2022-05-29, Ocon had 0 podiums in 5 starts at Monaco."]),
        _pred("pp-04", "Yuki Tsunoda", "2023 Spanish Grand Prix",
              {"grid": 16, "qualifying_pos": 16, "driver_pre_race_points": 4.0,
               "constructor_pre_race_points": 12.0, "circuit_avg_finish": 13.5, "constructor_reliability_5r": 0.9},
              0.04, "Not Podium", 14, [("constructor_reliability_5r", 0.02)],
              [("grid", -0.27), ("constructor_pre_race_points", -0.12)],
              [], ["circuit_avg_finish"]),
    ]
    return I + P