"""
Turn the team's REAL test sets into the item file the LLM evaluation reads.

  python -m evaluation.build_llm_snapshot                      # uses the default paths below
  python -m evaluation.build_llm_snapshot --use-classifier     # let Member 1's classifier pick the intent

Why: the gold facts must be "the results returned by the correct template at evaluation
time", not hand-written numbers. So this script replays every QA question through the app's
own flow (preprocessing -> session cache -> retriever) and freezes the retrieved rows in
evaluation/test_sets/llm_eval_items.json. eval_llms.py then runs every model on the SAME frozen
rows, so differences between models come from the models, not from the database.
Re-run it after Member 2 changes a template.

Input formats (JSON lists; only "id" and "question" / "driver_id" + "race_id" are required):

  qa_test_set.json
    {"id": "qa-07", "question": "And in 2020?", "previous": ["How many wins did Hamilton have in 2019?"],
     "intent": "driver_performance",        # optional gold intent; "out_of_scope" marks refusal items
     "key_fields": ["Wins"]}                # optional: row fields that a correct answer must contain
  prediction_cases.json
    {"id": "pc-01", "driver_id": 846, "race_id": 1121,
     "feature_values": {...},               # optional; computed with compute_prefill when absent
     "defaulted_fields": []}                # optional
"""
from __future__ import annotations

import argparse
import dataclasses
import enum
import json
from pathlib import Path
from typing import Any

from shared.intents import Intent

HERE = Path(__file__).parent / "test_sets"


def _jsonable(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=lambda o: o.value if isinstance(o, enum.Enum) else str(o)))


def build_qa_items(path: Path, use_classifier: bool) -> tuple[list[dict[str, Any]], list[str]]:
    try:
        from retrieval.retriever import retrieve
    except Exception as exc:  # Member 2 not finished: never freeze dev-stub data as "gold"
        raise SystemExit(f"retrieval.retriever.retrieve is not available yet ({exc}).\n"
                         "Wait for Member 2's retriever; fake rows must not become gold facts.")
    from app import backend, session_cache

    items: list[dict[str, Any]] = []
    notes: list[str] = []
    for case in json.loads(path.read_text(encoding="utf-8")):
        state = session_cache.new_state()
        gold_intent = Intent(case["intent"]) if case.get("intent") else None
        override = None if use_classifier else gold_intent
        decision = None
        for message in list(case.get("previous", [])) + [case["question"]]:
            pre = backend.preprocess(message, state, intent_override=override)
            state, decision = session_cache.process_turn(
                state, pre, check_slots=backend.check_slots(), resolve_race=backend.resolve_race)
        base = {"id": case["id"], "question": case["question"], "synthetic": False,
                "intent": (decision.intent or gold_intent or Intent.OUT_OF_SCOPE).value,
                "entities": _jsonable(dataclasses.asdict(decision.entities))}
        if case.get("key_fields"):
            base["key_fields"] = case["key_fields"]
        if decision.action == "refuse" or base["intent"] == Intent.OUT_OF_SCOPE.value:
            items.append({**base, "kind": "oos", "intent": Intent.OUT_OF_SCOPE.value})
        elif decision.action == "retrieve":
            result = retrieve(decision.intent, decision.entities)
            kind = "empty" if result.is_empty else "qa"  # "empty" items are skipped by the LLM metrics
            items.append({**base, "kind": kind, "retrieval": _jsonable(dataclasses.asdict(result))})
        else:
            notes.append(f"{case['id']}: skipped, action={decision.action} ({decision.message})")
    return items, notes


def build_prediction_items(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    try:
        from prediction.explainer import explain_prediction
        from prediction.feature_builder import compute_prefill
    except Exception as exc:
        return [], [f"prediction cases skipped: Member 2's prediction modules are not ready ({exc})"]
    items, notes = [], []
    for case in json.loads(path.read_text(encoding="utf-8")):
        feats = case.get("feature_values") or compute_prefill(case["driver_id"], case["race_id"])
        bundle = explain_prediction(feats, case.get("defaulted_fields", []), case["driver_id"], case["race_id"])
        data = bundle.to_dict()
        items.append({"id": case["id"], "kind": "prediction", "intent": Intent.PODIUM_PREDICTION.value,
                      "question": f"Explain the podium prediction for {data['driver']} at the {data['race']}",
                      "synthetic": False, "bundle": _jsonable(data)})
    return items, notes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qa", default=str(HERE / "qa_test_set.json"))
    p.add_argument("--pred", default=str(HERE / "prediction_cases.json"))
    p.add_argument("--out", default=str(HERE / "llm_eval_items.json"))
    p.add_argument("--use-classifier", action="store_true",
                   help="use Member 1's classifier instead of the gold intent in the test set")
    args = p.parse_args()

    items: list[dict[str, Any]] = []
    notes: list[str] = []
    for builder, path in ((lambda x: build_qa_items(x, args.use_classifier), args.qa), (build_prediction_items, args.pred)):
        if Path(path).exists() and Path(path).stat().st_size > 0:
            got, n = builder(Path(path))
            items += got
            notes += n
        else:
            notes.append(f"{path}: missing or empty, skipped")
    if not items:
        for n in notes:
            print("  note:", n)
        raise SystemExit("No items built, nothing written.")
    Path(args.out).write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    kinds = {k: sum(1 for i in items if i["kind"] == k) for k in ("qa", "empty", "oos", "prediction")}
    print(f"Wrote {len(items)} items to {args.out}: {kinds}")
    for n in notes:
        print("  note:", n)


if __name__ == "__main__":
    main()