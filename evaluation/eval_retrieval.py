import json
from pathlib import Path
from math import isclose

from retrieval.retriever import retrieve
from shared.intents import Intent
from shared.schemas import ExtractedEntities, YearRange


TEST_FILE = (
    Path(__file__).resolve().parent
    / "test_sets"
    / "qa_test_set.json"
)


def values_match(actual, expected):
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and isclose(
            actual, expected, rel_tol=1e-6
        )

    return actual == expected


def run_evaluation():
    with open(TEST_FILE, encoding="utf-8") as f:
        cases = json.load(f)

    passed = 0
    failed = 0
    empty_passed = 0

    for case in cases:
        try:
            entity_data = case["entities"].copy()

            if entity_data.get("year_range"):
                entity_data["year_range"] = YearRange(
                    **entity_data["year_range"]
                )

            entities = ExtractedEntities(**entity_data)

            result = retrieve(
                intent=Intent(case["intent"]),
                entities=entities,
                question=case["question"]
            )

            assert result.template_name == case["expected_template"], (
                f"Wrong template: {result.template_name}"
            )


            if case.get("expected_empty", False):
                assert result.is_empty, (
                    "Expected an empty result"
                )

                assert result.rows == [], (
                    "Expected no result rows"
                )

                passed += 1
                empty_passed += 1
                print(f"[PASS] {case['id']} - {case['question']}")
                continue

            assert not result.is_empty, "Unexpected empty result"



            if case.get("expected_graph"):
                assert result.is_graph and result.graph_data, "Graph missing"
                ids = {node["id"] for node in result.graph_data.nodes}
                assert ids and result.graph_data.edges, "Empty graph"
                assert all(edge["source"] in ids and edge["target"] in ids
                           for edge in result.graph_data.edges), "Dangling graph edge"
                json.dumps(result.to_dict())

            expected = case["expected"]
            expected_rows = expected if isinstance(expected, list) else [expected]
            remaining = list(result.rows)
            for expected_row in expected_rows:
                index = next((i for i, row in enumerate(remaining)
                              if all(key in row and values_match(row[key], value)
                                     for key, value in expected_row.items())), None)
                assert index is not None, f"Expected {expected_row}, got {result.rows}"
                remaining.pop(index)
            if isinstance(expected, list):
                assert not remaining, "Unexpected additional rows"

            passed += 1
            print(f"[PASS] {case['id']} - {case['question']}")

        except Exception as e:
            failed += 1
            print(f"[FAIL] {case['id']} - {case['question']}")
            print(f"       Reason: {e}")

    total = len(cases)

    print("\n--- EVALUATION SUMMARY ---")
    print(f"Total: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    print(f"Factual cases passed: {passed - empty_passed}/{sum(not c.get('expected_empty', False) for c in cases)}")
    print(f"Empty cases passed: {empty_passed}/{sum(c.get('expected_empty', False) for c in cases)}")
    if total:
        print(f"Accuracy: {passed / total * 100:.2f}%")


    return failed == 0


if __name__ == "__main__":
    raise SystemExit(0 if run_evaluation() else 1)

