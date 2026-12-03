"""
Tests for the prediction-form validation and the backend fallbacks.

Run from the project root:
    python -m unittest app.tests.test_form_and_backend -v
"""

import unittest

from app import backend
from app.form_validation import validate_features
from app.session_cache import new_state, process_turn
from shared.intents import Intent
from shared.schemas import ExtractedEntities, FeatureSpec, RetrievalResult

SPECS = [
    FeatureSpec("grid", "Starting grid position", "int", 0, 26, default=10, unit="position"),
    FeatureSpec("gap_to_pole_pct", "Qualifying gap to pole", "float", 0.0, 100.0, default=1.5, unit="%"),
    FeatureSpec("is_home_race", "Home race", "category", default=0, options=[0, 1]),
]
GOOD = {"grid": 3, "gap_to_pole_pct": 0.4, "is_home_race": 1}


class Validation(unittest.TestCase):

    def test_valid_row_passes(self):
        clean, errors = validate_features(GOOD, SPECS)
        self.assertEqual(errors, {})
        self.assertEqual(clean, {"grid": 3, "gap_to_pole_pct": 0.4, "is_home_race": 1})
        self.assertIsInstance(clean["grid"], int)

    def test_missing_is_refused(self):
        _, errors = validate_features({**GOOD, "grid": None}, SPECS)
        self.assertIn("grid", errors)
        self.assertIn("missing", errors["grid"])

    def test_out_of_range_is_refused(self):
        _, errors = validate_features({**GOOD, "grid": 30, "gap_to_pole_pct": -1.0}, SPECS)
        self.assertIn("between 0–26 position (got 30)", errors["grid"])
        self.assertIn("gap_to_pole_pct", errors)

    def test_bounds_are_inclusive(self):
        _, errors = validate_features({**GOOD, "grid": 26, "gap_to_pole_pct": 0.0}, SPECS)
        self.assertEqual(errors, {})

    def test_non_integer_grid_refused(self):
        _, errors = validate_features({**GOOD, "grid": 2.5}, SPECS)
        self.assertIn("whole number", errors["grid"])

    def test_bad_category_and_text_refused(self):
        _, errors = validate_features({**GOOD, "is_home_race": 2, "gap_to_pole_pct": "fast"}, SPECS)
        self.assertIn("is_home_race", errors)
        self.assertIn("must be a number", errors["gap_to_pole_pct"])


class Fallbacks(unittest.TestCase):

    def _retrieval(self, rows):
        return RetrievalResult(intent=Intent.DRIVER_PERFORMANCE, template_name="t", cypher="RETURN 1",
                               rows=rows, is_empty=not rows, scope_note="Grand Prix results only.")

    def test_empty_result_never_calls_llm(self):
        dual = backend.answer("q", ExtractedEntities(), self._retrieval([]), ["m1", "m2"])
        self.assertEqual([r.answer for r in dual.responses], [backend.NO_DATA_MSG] * 2)
        self.assertTrue(all(r.error is None for r in dual.responses))

    def test_llm_missing_shows_api_error_and_rows(self):
        rows = [{"Driver": "Lewis Hamilton", "Points": 347.0, "Wins": 11}]
        dual = backend.answer("q", ExtractedEntities(), self._retrieval(rows), ["m1", "m2"])
        for r in dual.responses:
            self.assertEqual(r.error, "API connection error")
            self.assertIn("Lewis Hamilton", r.answer)
            self.assertIn("Points: 347", r.answer)
        self.assertEqual([r.model_id for r in dual.responses], ["m1", "m2"])

    def test_rows_to_text_truncates(self):
        rows = [{"n": i} for i in range(15)]
        text = backend.rows_to_text(self._retrieval(rows), max_rows=10)
        self.assertIn("5 more rows", text)


class RealExtractorIntegration(unittest.TestCase):
    """Uses Member 1's real EntityExtractor + pipeline (unchanged) through the adapter."""

    @classmethod
    def setUpClass(cls):
        try:
            backend.get_extractor()
        except Exception as exc:  # e.g. rapidfuzz not installed
            raise unittest.SkipTest(f"EntityExtractor unavailable: {exc}")

    def _turn(self, state, msg, intent=None):
        pre = backend.preprocess(msg, state, intent_override=intent)
        return process_turn(state, pre, resolve_race=backend.resolve_race)

    def test_followup_chain_through_real_extractor(self):
        s = new_state()
        s, d = self._turn(s, "How many points did Lewis Hamilton score in 2019?", Intent.DRIVER_PERFORMANCE)
        self.assertEqual([x["name"] for x in d.entities.drivers], ["Lewis Hamilton"])

        s, d = self._turn(s, "And in 2020?")
        self.assertEqual(d.intent, Intent.DRIVER_PERFORMANCE)
        self.assertEqual([x["name"] for x in d.entities.drivers], ["Lewis Hamilton"])
        self.assertEqual(d.entities.season, 2020)

        s, d = self._turn(s, "What about Norris?")
        self.assertEqual([x["name"] for x in d.entities.drivers], ["Lando Norris"])
        self.assertEqual(d.entities.season, 2020)

        s, d = self._turn(s, "What's the weather in Cairo?", Intent.OUT_OF_SCOPE)
        self.assertEqual(d.action, "refuse")
        self.assertEqual([x["name"] for x in s.entities.drivers], ["Lando Norris"])

    def test_ambiguous_name_then_typed_reply(self):
        s = new_state()
        s, d = self._turn(s, "How many wins did Schumacher have at Silverstone?", Intent.DRIVER_PERFORMANCE)
        self.assertEqual(d.action, "clarify")
        self.assertIn("Michael Schumacher", d.ambiguous_options)

        s, d = self._turn(s, "Michael")
        self.assertEqual(d.action, "retrieve")
        self.assertEqual([x["name"] for x in d.entities.drivers], ["Michael Schumacher"])
        self.assertTrue(d.entities.circuits)

    def test_race_followup_resolves_real_race(self):
        s = new_state()
        s, d = self._turn(s, "Who won the 2019 German Grand Prix?", Intent.RACE_AND_CIRCUIT_FACTS)
        self.assertEqual(d.entities.race["year"], 2019)
        s, d = self._turn(s, "And in 2018?")
        self.assertEqual(d.entities.race["year"], 2018)
        self.assertIsNotNone(d.entities.race["raceId"])


if __name__ == "__main__":
    unittest.main()
