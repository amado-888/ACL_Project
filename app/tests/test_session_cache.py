"""
Tests for app/session_cache.py (pure logic, no Streamlit needed).

Run from the project root:
    python -m unittest app.tests.test_session_cache -v

Each test hand-builds the PreprocessResult that preprocessing is expected to
return for a message (only what that message itself contains), then checks
how the session cache combines it with earlier turns.
"""

import unittest

from app.session_cache import (
    OUT_OF_SCOPE_MSG,
    cache_summary,
    new_state,
    process_turn,
)
from shared.intents import Intent
from shared.schemas import ExtractedEntities, PreprocessResult, YearRange

HAMILTON = {"driverId": 1, "name": "Lewis Hamilton"}
NORRIS = {"driverId": 846, "name": "Lando Norris"}
LECLERC = {"driverId": 844, "name": "Charles Leclerc"}
M_SCHUMACHER = {"driverId": 30, "name": "Michael Schumacher"}
MERCEDES = {"constructorId": 131, "name": "Mercedes"}
WILLIAMS = {"constructorId": 3, "name": "Williams"}
SILVERSTONE = {"circuitId": 9, "name": "Silverstone Circuit"}
GERMAN_2019 = {"raceId": 1020, "name": "German Grand Prix", "year": 2019}


def pre(msg, intent=None, followup=False, **ents):
    return PreprocessResult(
        raw_message=msg,
        intent=intent,
        entities=ExtractedEntities(**ents),
        is_followup=followup,
    )


def run(state, *turns, **hooks):
    """Feed several PreprocessResults through the cache; return final state + last decision."""
    decision = None
    for p in turns:
        state, decision = process_turn(state, p, **hooks)
    return state, decision


class FollowUps(unittest.TestCase):
    """The four follow-up examples from the milestone description."""

    def setUp(self):
        q1 = pre("How many points did Hamilton score in 2019?", Intent.DRIVER_PERFORMANCE,
                 drivers=[HAMILTON], season=2019)
        self.state, _ = process_turn(new_state(), q1)

    def test_and_in_2020_keeps_driver_replaces_season(self):
        state, d = process_turn(self.state, pre("And in 2020?", season=2020))
        self.assertEqual(d.action, "retrieve")
        self.assertEqual(d.intent, Intent.DRIVER_PERFORMANCE)
        self.assertEqual(d.entities.drivers, [HAMILTON])
        self.assertEqual(d.entities.season, 2020)
        self.assertTrue(d.is_followup)
        self.assertIn("drivers", d.carried_slots)
        self.assertIn("season", d.replaced_slots)

    def test_what_about_norris_keeps_season_replaces_driver(self):
        state, d = process_turn(self.state, pre("What about Norris?", drivers=[NORRIS]))
        self.assertEqual(d.entities.drivers, [NORRIS])
        self.assertEqual(d.entities.season, 2019)
        self.assertEqual(d.intent, Intent.DRIVER_PERFORMANCE)

    def test_bare_year_reuses_driver(self):
        _, d = process_turn(self.state, pre("2021?", season=2021))
        self.assertEqual(d.entities.drivers, [HAMILTON])
        self.assertEqual(d.entities.season, 2021)

    def test_pronoun_new_question_reuses_driver(self):
        # Has its own intent, but "he" refers back to Hamilton
        p = pre("How many points did he score in 2019?", Intent.DRIVER_PERFORMANCE, season=2019)
        _, d = process_turn(self.state, p)
        self.assertEqual(d.entities.drivers, [HAMILTON])
        self.assertFalse(d.is_followup)
        self.assertEqual(d.carried_slots, ["drivers"])

    def test_out_of_scope_does_not_clear_cache(self):
        state, d = process_turn(self.state, pre("What's the weather in Cairo?", Intent.OUT_OF_SCOPE))
        self.assertEqual(d.action, "refuse")
        self.assertEqual(d.message, OUT_OF_SCOPE_MSG)
        self.assertEqual(state.entities.drivers, [HAMILTON])
        self.assertEqual(state.last_intent, Intent.DRIVER_PERFORMANCE)
        # ...and the next follow-up still works
        _, d = process_turn(state, pre("And in 2020?", season=2020))
        self.assertEqual(d.entities.drivers, [HAMILTON])
        self.assertEqual(d.intent, Intent.DRIVER_PERFORMANCE)

    def test_chain_of_followups(self):
        state, d = run(
            self.state,
            pre("What about Norris?", drivers=[NORRIS]),
            pre("And in 2022?", season=2022),
            pre("Who's the weather?", Intent.OUT_OF_SCOPE),
            pre("2023?", season=2023),
        )
        self.assertEqual(d.entities.drivers, [NORRIS])
        self.assertEqual(d.entities.season, 2023)
        self.assertEqual(state.turn_id, 5)


class NewQuestions(unittest.TestCase):

    def test_new_question_does_not_inherit_unrelated_slots(self):
        state, _ = process_turn(new_state(), pre(
            "How many wins did Hamilton have at Silverstone before 2020?", Intent.DRIVER_PERFORMANCE,
            drivers=[HAMILTON], circuits=[SILVERSTONE], year_range=YearRange(None, 2019)))
        _, d = process_turn(state, pre(
            "How many podiums did Leclerc get in 2022?", Intent.DRIVER_PERFORMANCE,
            drivers=[LECLERC], season=2022))
        self.assertEqual(d.entities.drivers, [LECLERC])
        self.assertEqual(d.entities.circuits, [])          # Silverstone NOT carried over
        self.assertIsNone(d.entities.year_range)
        self.assertEqual(d.carried_slots, [])

    def test_team_reference_carries_constructor(self):
        state, _ = process_turn(new_state(), pre(
            "How reliable was Williams between 2014 and 2021?", Intent.CONSTRUCTOR_PERFORMANCE,
            constructors=[WILLIAMS], year_range=YearRange(2014, 2021)))
        _, d = process_turn(state, pre(
            "How many points did they score in 2018?", Intent.CONSTRUCTOR_PERFORMANCE, season=2018))
        self.assertEqual(d.entities.constructors, [WILLIAMS])
        self.assertEqual(d.entities.season, 2018)

    def test_no_intent_and_empty_cache_asks_to_rephrase(self):
        state, d = process_turn(new_state(), pre("hmm, 2021?", season=2021))
        self.assertEqual(d.action, "clarify")
        self.assertEqual(d.clarification_type, "rephrase")
        self.assertIsNone(state.last_intent)


class TimeSlot(unittest.TestCase):

    def test_season_replaces_year_range(self):
        state, _ = process_turn(new_state(), pre(
            "How reliable was Williams between 2014 and 2021?", Intent.CONSTRUCTOR_PERFORMANCE,
            constructors=[WILLIAMS], year_range=YearRange(2014, 2021)))
        _, d = process_turn(state, pre("And in 2022?", season=2022))
        self.assertEqual(d.entities.season, 2022)
        self.assertIsNone(d.entities.year_range)

    def test_year_range_replaces_season(self):
        state, _ = process_turn(new_state(), pre(
            "Mercedes points in 2020?", Intent.CONSTRUCTOR_PERFORMANCE, constructors=[MERCEDES], season=2020))
        _, d = process_turn(state, pre("What about between 2014 and 2016?", year_range=YearRange(2014, 2016)))
        self.assertIsNone(d.entities.season)
        self.assertEqual(d.entities.year_range, YearRange(2014, 2016))
        self.assertEqual(d.entities.constructors, [MERCEDES])

    def test_race_followup_moves_race_to_new_year(self):
        state, _ = process_turn(new_state(), pre(
            "Who won the 2019 German Grand Prix?", Intent.RACE_AND_CIRCUIT_FACTS,
            race=GERMAN_2019, season=2019))
        resolver = lambda name, year: {"raceId": 999, "name": name, "year": year} if year == 2018 else None

        _, d = process_turn(state, pre("And in 2018?", season=2018), resolve_race=resolver)
        self.assertEqual(d.entities.race, {"raceId": 999, "name": "German Grand Prix", "year": 2018})

        # No German GP in 2020 -> keep the name, no id, so retrieval says "no data"
        _, d = process_turn(state, pre("And in 2020?", season=2020), resolve_race=resolver)
        self.assertEqual(d.entities.race, {"raceId": None, "name": "German Grand Prix", "year": 2020})


class Clarifications(unittest.TestCase):

    def test_ambiguous_name_then_reply(self):
        amb = PreprocessResult(
            raw_message="How many wins did Schumacher have at Silverstone?",
            intent=Intent.DRIVER_PERFORMANCE,
            entities=ExtractedEntities(circuits=[SILVERSTONE]),
            needs_clarification=True,
            clarification_type="ambiguous_entity",
            clarification_msg="Which 'Schumacher' do you mean: Michael Schumacher, Ralf Schumacher, Mick Schumacher?",
            ambiguous_options=["Michael Schumacher", "Ralf Schumacher", "Mick Schumacher"],
        )
        state, d = process_turn(new_state(), amb)
        self.assertEqual(d.action, "clarify")
        self.assertEqual(len(d.ambiguous_options), 3)
        self.assertIsNotNone(state.pending_clarification)
        self.assertEqual(state.entities.drivers, [])        # Cache not committed yet

        state, d = process_turn(state, pre("Michael", drivers=[M_SCHUMACHER]))
        self.assertEqual(d.action, "retrieve")
        self.assertEqual(d.intent, Intent.DRIVER_PERFORMANCE)
        self.assertEqual(d.entities.drivers, [M_SCHUMACHER])
        self.assertEqual(d.entities.circuits, [SILVERSTONE])
        self.assertIsNone(state.pending_clarification)

    def test_ambiguous_followup_replaces_cached_driver(self):
        state, _ = process_turn(new_state(), pre(
            "Hamilton points in 2020?", Intent.DRIVER_PERFORMANCE, drivers=[HAMILTON], season=2020))
        amb = PreprocessResult(
            raw_message="What about Schumacher?",
            entities=ExtractedEntities(),
            needs_clarification=True,
            clarification_type="ambiguous_entity",
            clarification_msg="Which 'Schumacher'?",
            ambiguous_options=["Michael Schumacher", "Ralf Schumacher", "Mick Schumacher"],
        )
        state, _ = process_turn(state, amb)
        _, d = process_turn(state, pre("Michael", drivers=[M_SCHUMACHER]))
        self.assertEqual(d.entities.drivers, [M_SCHUMACHER])  # Hamilton replaced, not added
        self.assertEqual(d.entities.season, 2020)             # Cached season kept
        self.assertEqual(d.intent, Intent.DRIVER_PERFORMANCE)

    def test_new_question_instead_of_answering_drops_pending(self):
        amb = PreprocessResult(
            raw_message="Schumacher wins?", intent=Intent.DRIVER_PERFORMANCE,
            needs_clarification=True, clarification_type="ambiguous_entity",
            ambiguous_options=["Michael Schumacher", "Mick Schumacher"])
        state, _ = process_turn(new_state(), amb)
        state, d = process_turn(state, pre(
            "Who won the 2019 German Grand Prix?", Intent.RACE_AND_CIRCUIT_FACTS, race=GERMAN_2019, season=2019))
        self.assertEqual(d.intent, Intent.RACE_AND_CIRCUIT_FACTS)
        self.assertIsNone(state.pending_clarification)

    def test_missing_slot_checked_after_merge(self):
        def needs_driver(intent, e):
            return "Which driver do you mean?" if intent == Intent.DRIVER_PERFORMANCE and not e.drivers else None

        # Cache has a driver -> no question asked
        state, _ = process_turn(new_state(), pre(
            "Hamilton points in 2019?", Intent.DRIVER_PERFORMANCE, drivers=[HAMILTON], season=2019))
        _, d = process_turn(state, pre("2021?", season=2021), check_slots=needs_driver)
        self.assertEqual(d.action, "retrieve")

        # Empty cache -> asked, then the reply completes the question
        state, d = process_turn(new_state(), pre(
            "How many podiums in 2022?", Intent.DRIVER_PERFORMANCE, season=2022), check_slots=needs_driver)
        self.assertEqual(d.action, "clarify")
        self.assertEqual(d.clarification_type, "missing_entity")
        state, d = process_turn(state, pre("Leclerc", drivers=[LECLERC]), check_slots=needs_driver)
        self.assertEqual(d.action, "retrieve")
        self.assertEqual(d.entities.drivers, [LECLERC])
        self.assertEqual(d.entities.season, 2022)

    def test_rephrase_is_not_parked(self):
        unsure = PreprocessResult(raw_message="asdf", needs_clarification=True,
                                  clarification_type="rephrase", clarification_msg="Please rephrase.")
        state, d = process_turn(new_state(), unsure)
        self.assertEqual(d.action, "clarify")
        self.assertIsNone(state.pending_clarification)


class PredictionAndState(unittest.TestCase):

    def test_prediction_sets_prefill_and_view(self):
        p = pre("Predict Norris starting P3 at the 2024 Miami Grand Prix", Intent.PODIUM_PREDICTION,
                drivers=[NORRIS], race={"raceId": 1110, "name": "Miami Grand Prix", "year": 2024},
                season=2024, pre_race_features={"grid": 3})
        state, d = process_turn(new_state(), p)
        self.assertEqual(d.action, "predict")
        self.assertEqual(state.active_view, "prediction")
        self.assertEqual(state.prefill_prediction.drivers, [NORRIS])
        self.assertEqual(state.prefill_prediction.pre_race_features, {"grid": 3})

    def test_input_state_not_mutated(self):
        s0 = new_state()
        s1, _ = process_turn(s0, pre("Hamilton 2019 points", Intent.DRIVER_PERFORMANCE,
                                     drivers=[HAMILTON], season=2019))
        self.assertEqual(s0.turn_id, 0)
        self.assertEqual(s0.entities.drivers, [])
        self.assertEqual(s1.turn_id, 1)

    def test_cache_summary(self):
        state, _ = process_turn(new_state(), pre(
            "Hamilton wins at Silverstone before 2020", Intent.DRIVER_PERFORMANCE,
            drivers=[HAMILTON], circuits=[SILVERSTONE], year_range=YearRange(None, 2019)))
        s = cache_summary(state)
        self.assertEqual(s["Driver(s)"], "Lewis Hamilton")
        self.assertEqual(s["Year range"], "…–2019")
        self.assertNotIn("Season", s)


if __name__ == "__main__":
    unittest.main()
