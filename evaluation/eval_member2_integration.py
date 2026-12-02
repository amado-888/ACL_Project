"""Additional checks; no trained model needed. Run with --live for local Neo4j."""
import argparse
import json
import math
import re
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
import pandas as pd
import numpy as np
from shared.intents import Intent
from shared.schemas import ExtractedEntities as E, YearRange, FeatureContribution
from retrieval.retriever import retrieve
from retrieval.cypher_templates import CYPHER_TEMPLATES
from retrieval.prediction_context import get_prediction_context, get_driver_history
from prediction.feature_builder import build_features
from prediction.feature_specs import FEATURE_NAMES
from prediction.historical_features import historical_inputs, historical_outcome, previous_standings
from prediction.bundle import assemble_prediction_bundle
from prediction.predictor import predict_podium

ROOT = Path(__file__).resolve().parents[1]
DRIVER = {"driverId": 1}
RACE = {"raceId": 1020, "year": 2019}
CIRCUIT = {"circuitId": 9}
TEAM = {"constructorId": 131}


def expect_error(fn, kind=ValueError):
    try:
        fn()
    except kind:
        return
    raise AssertionError(f"Expected {kind.__name__}")


def entities(data):
    data = dict(data)
    if data.get("year_range"):
        data["year_range"] = YearRange(**data["year_range"])
    return E(**data)


def check(name, fn):
    fn()
    print(f"PASS {name}")


def check_routing():
    cases = json.loads((ROOT / "evaluation/test_sets/qa_test_set.json").read_text())
    with patch("retrieval.retriever.Neo4jClient") as client:
        client.return_value.execute_graph_query.return_value = []
        for c in cases:
            r = retrieve(Intent(c["intent"]), entities(c["entities"]), question=c["question"])
            assert r.template_name == c["expected_template"], c["id"]
            assert set(re.findall(r"\$(\w+)", r.cypher)) == set(r.params), c["id"]
        assert sum(map(len, CYPHER_TEMPLATES.values())) == 32
        assert all(len(t) == 4 for t in CYPHER_TEMPLATES.values())
        print(f"  {len(cases)} existing routes and parameter sets checked (mock DB)")


def check_invalid():
    with patch("retrieval.retriever.Neo4jClient") as client:
        bad = [
            (Intent.DRIVER_PERFORMANCE, E(season=2021), None, "points"),
            (Intent.DRIVER_PERFORMANCE, E(drivers=[{}], season=2021), None, "points"),
            (Intent.DRIVER_PERFORMANCE, E(drivers=[{"driverId": True}], season=2021), None, "points"),
            (Intent.DRIVER_PERFORMANCE, E(drivers=[DRIVER], season="2021"), None, "points"),
            (Intent.HEAD_TO_HEAD, E(drivers=[DRIVER, DRIVER]), "teammate_comparison", ""),
            (Intent.HEAD_TO_HEAD, E(drivers=[DRIVER], constructors=[TEAM]), None, "compare"),
            (Intent.CONSTRUCTOR_PERFORMANCE, E(constructors=[TEAM, {"constructorId":9}], year_range=YearRange(2014,2021)), None, "reliability"),
            (Intent.DRIVER_PERFORMANCE, E(drivers=[DRIVER], circuits=[CIRCUIT], year_range=YearRange(2021,2019)), None, "wins at Silverstone"),
            (Intent.RACE_AND_CIRCUIT_FACTS, E(circuits=[CIRCUIT,{"circuitId":1}]), None, "where"),
            (Intent.RACE_AND_CIRCUIT_FACTS, E(race=RACE, season=2020), None, "who won"),
            (Intent.DRIVER_PERFORMANCE, E(drivers=[DRIVER], race=RACE, season=2019), None, "points"),
            (Intent.RETIREMENTS_AND_DNFS, E(drivers=[DRIVER], season=2021), None, "weather"),
            (Intent.DRIVER_PERFORMANCE, E(drivers=[DRIVER], season=2021), "race_podium", ""),
            (Intent.OUT_OF_SCOPE, E(), None, "What is the weather?"),
        ]
        for intent, e, template, q in bad:
            expect_error(lambda: retrieve(intent,e,template_name=template,question=q))
        client.assert_not_called()
        print(f"  {len(bad)} invalid/unsupported requests rejected before DB access")


def check_filters_followup():
    with patch("retrieval.retriever.Neo4jClient") as client:
        client.return_value.execute_graph_query.return_value = []
        first = retrieve(Intent.DRIVER_PERFORMANCE,E(drivers=[DRIVER],season=2021),question="How many points?")
        follow = retrieve(first.intent,E(drivers=[DRIVER],season=2020),template_name=first.template_name,question="And in 2020?")
        assert follow.params["year"] == 2020 and follow.template_name == first.template_name
        for yr, start, cutoff in [(YearRange(2017,2019),2017,"2020-01-01"),(YearRange(start=2019),2019,None),(YearRange(end=2019),None,"2020-01-01")]:
            r = retrieve(Intent.DRIVER_PERFORMANCE,E(drivers=[DRIVER],circuits=[CIRCUIT],year_range=yr),question="Wins at Silverstone?")
            assert r.params["start_year"] == start and r.params["before_date"] == cutoff
        r = retrieve(Intent.DRIVER_PERFORMANCE,E(drivers=[DRIVER],circuits=[CIRCUIT],season=2020),question="Average finishing position at Silverstone?")
        assert r.params["start_year"] == 2020 and r.params["before_date"] == "2021-01-01"
        r = retrieve(Intent.CONSTRUCTOR_PERFORMANCE,E(constructors=[TEAM],season=2021),question="How reliable?")
        assert r.params["start_year"] == r.params["end_year"] == 2021
        for intent,q,template in [(Intent.PIT_STOPS_AND_STRATEGY,"Average pit stop duration?","driver_race_pit_stops"),
                                  (Intent.PIT_STOPS_AND_STRATEGY,"Fastest pit stop?","driver_race_pit_stops"),
                                  (Intent.RACE_AND_CIRCUIT_FACTS,"Did Hamilton finish on the podium?","driver_race_result"),
                                  (Intent.QUALIFYING_AND_GRID,"Did Hamilton qualify in the top three?","driver_race_qualifying")]:
            r = retrieve(intent,E(drivers=[DRIVER],race=RACE),question=q)
            assert r.template_name == template
        client.return_value.execute_graph_query.return_value = [{"Driver":"Lewis Hamilton"}]
        r = retrieve(Intent.HEAD_TO_HEAD,E(drivers=[DRIVER,{"driverId":999999}],season=2021),question="Compare points")
        assert "incomplete" in r.scope_note


def check_prediction_cases(data):
    cases = json.loads((ROOT / "evaluation/test_sets/prediction_cases.json").read_text())
    classes = set()
    for c in cases:
        v = historical_inputs(c["driver_id"],c["race_id"],data)
        assert v["constructor_id"] == c["constructor_id"]
        assert v["driver"] == c["driver"] and v["race"] == c["race"]
        assert set(v["feature_values"]) == set(FEATURE_NAMES)
        for k, expected in c["feature_values"].items():
            actual = v["feature_values"][k]
            assert (actual is None if expected is None else math.isclose(actual,expected,abs_tol=1e-9)), (c["id"],k)
        assert historical_outcome(c["driver_id"],c["race_id"],data) == {"actual_finish":c["actual_finish"],"actual_class":c["actual_class"]}
        classes.add(c["actual_class"])
        frame,_ = build_features(v["feature_values"],strict_standings=True)
        assert frame.shape == (1,8) and list(frame.columns) == FEATURE_NAMES
        if c["id"] == "PRED007":
            assert v["feature_values"]["prev_driver_points"] == 223
            assert v["feature_values"]["prev_constructor_points"] == 407
        else:
            assert all(v["feature_values"][k] == 0 for k in FEATURE_NAMES if k.startswith("prev_"))
        print(f"  {c['id']} prepared; actual finish P{c['actual_finish']} (not a prediction)")
    assert len(cases) >= 5 and classes == {0,1}
    return cases


def check_leakage(data):
    # Alter the target result's outcomes; input features must remain identical.
    first = historical_inputs(844,1074,data)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for name in ("races","drivers","circuits","qualifying"):
            (root / f"{name}.csv").symlink_to((data / f"{name}.csv").resolve())
        result = pd.read_csv(data / "results.csv")
        mask = result.raceId.eq(1074) & result.driverId.eq(844)
        result.loc[mask,["positionOrder","points","laps","statusId"]] = [20,0,1,5]
        result.to_csv(root / "results.csv",index=False)
        assert historical_inputs(844,1074,root) == first
        assert historical_outcome(844,1074,root)["actual_class"] == 0
        # Artificial standings exercise previous-round logic independently.
        races = pd.DataFrame({"raceId":[10,11,12],"year":[2020]*3,"round":[1,2,3],"date":["2020-01-01","2020-01-08","2020-01-15"]})
        standings = pd.DataFrame({"raceId":[10,11,12],"driverId":[1]*3,"points":[25,999,9999],"wins":[1,99,999]})
        standings.to_csv(root / "driver_standings.csv",index=False)
        assert previous_standings(root,races,races.iloc[1],"driver",1) == (25.0,1)
        expect_error(lambda: previous_standings(root,races,races.iloc[1],"constructor",131),FileNotFoundError)
    with patch("retrieval.prediction_context.Neo4jClient") as client:
        client.return_value.execute_query.return_value = []
        expect_error(lambda: get_prediction_context(1,131,999999))
        client.return_value.close.assert_called_once()
    with patch("retrieval.prediction_context.Neo4jClient") as client:
        client.return_value.execute_query.side_effect = [[{"valid":1}], [{"Previous_Races":0}],[],[{"Recent_Races":0}],[]]
        context = get_prediction_context(1,131,36)
        assert len(context) == 4
        assert client.call_count == 1 and client.return_value.execute_query.call_count == 5
        client.return_value.close.assert_called_once()


def check_bundle_and_mock(cases):
    values = cases[0]["feature_values"]
    model = Mock(); model.classes_ = np.array([1,0]); model.predict_proba.return_value = [[0.8,0.2]]
    prep = Mock(); prep.transform.side_effect = lambda df: df.to_numpy()
    with patch("prediction.predictor.load_model_artifacts",return_value=(model,prep)):
        pred = predict_podium(values)
        assert pred["predicted_class"] == 1 and pred["probability"] == 0.8
        bundle = assemble_prediction_bundle(cases[0]["driver"],cases[0]["race"],values,pred,{"driver_history":{"Previous_Races":12}})
        assert bundle.predicted_class == "Podium" and bundle.actual_finish is None
        assert not bundle.positive_contributions and not bundle.negative_contributions
        json.dumps(bundle.to_dict(),allow_nan=False)
        missing_pace = dict(values, gap_to_pole_pct=None)
        test_bundle = assemble_prediction_bundle("Mock driver", "Mock race", missing_pace, pred, {},
            shap_contributions=[FeatureContribution("grid", 1, .1), FeatureContribution("driver_age", 24.4, -.02)])
        assert test_bundle.feature_values["gap_to_pole_pct"] is None
        assert "gap_to_pole_pct" in test_bundle.defaulted_fields
        assert len(test_bundle.positive_contributions) == len(test_bundle.negative_contributions) == 1
        json.dumps(test_bundle.to_dict(),allow_nan=False)
        model.predict_proba.return_value = [[0.2,0.8]]
        assert predict_podium(values)["predicted_class"] == 0
        expect_error(lambda: predict_podium(values,threshold=1.0))
    missing = dict(values); missing.pop("prev_driver_points")
    expect_error(lambda: build_features(missing,strict_standings=True))


def check_live(data):
    # Independent expected values from source rows for the changed circuit/pit filters.
    results = pd.read_csv(data / "results.csv",na_values=[r"\N"])
    races = pd.read_csv(data / "races.csv")
    r = results.merge(races[["raceId","year","circuitId"]],on="raceId")
    r = r[r.driverId.eq(1) & r.circuitId.eq(9) & r.year.between(2017,2019)]
    actual = retrieve(Intent.DRIVER_PERFORMANCE,E(drivers=[DRIVER],circuits=[CIRCUIT],year_range=YearRange(2017,2019)),question="How many wins at Silverstone?")
    assert actual.rows[0]["Entries"] == len(r)
    assert actual.rows[0]["Wins"] == int(r.position.eq(1).sum())
    p = pd.read_csv(data / "pit_stops.csv")
    p = p[p.driverId.eq(1) & p.raceId.eq(1020) & p.milliseconds.gt(0)]
    actual = retrieve(Intent.PIT_STOPS_AND_STRATEGY,E(drivers=[DRIVER],race=RACE),question="What was Hamilton's average pit stop duration?")
    assert math.isclose(actual.rows[0]["Average_Duration_Seconds"],round(p.milliseconds.mean()/1000,2))
    before, after = get_driver_history(1,1020),get_driver_history(1,1021)
    assert after["Previous_Races"] == before["Previous_Races"]+1
    assert after["Previous_Points"] == before["Previous_Points"]+2
    context = get_prediction_context(1,131,1020)
    assert context["driver_history"]["Previous_Races"] == 239
    assert context["circuit_history"]["Previous_Entries"] == 6
    assert context["recent_form"]["Recent_Races"] == 5
    assert context["constructor_history"]["Previous_Races"] == 10
    rookie = get_prediction_context(1,1,36)
    assert rookie["driver_history"]["Previous_Races"] == 0
    expect_error(lambda: get_prediction_context(1,131,999999999))
    print("  Circuit filter, race pit average, historical cutoff, combined context, rookie, unknown race")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=ROOT)
    parser.add_argument("--live",action="store_true",help="Also query your local Neo4j")
    args = parser.parse_args()
    check("existing routes and mappings",check_routing)
    check("invalid inputs",check_invalid)
    check("filters and follow-up reuse",check_filters_followup)
    cases = check_prediction_cases(args.data)
    print("PASS historical prediction case preparation")
    check("leakage and context safeguards",lambda:check_leakage(args.data))
    check("bundle and mock inference",lambda:check_bundle_and_mock(cases))
    if args.live:
        check("live Neo4j integration",lambda:check_live(args.data))
    else:
        print("SKIP live Neo4j integration (use --live)")
    print("Member 2 integration checks passed. Run live prediction evaluation separately.")

if __name__ == "__main__":
    main()
