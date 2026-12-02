import json
from pathlib import Path
import time
from typing import Any

from preprocessing.intent_neural import NeuralIntentClassifier
from preprocessing.intent_rule import RuleIntentClassifier
from shared.intents import Intent


EVAL_DIR = Path(__file__).resolve().parent
TEST_SET_PATH = EVAL_DIR / "test_sets" / "intent_test_set.json"
OUTPUT_PATH = EVAL_DIR / "intent_eval_results.json"

ALL_LABELS: list[str] = [intent.value for intent in Intent]
SHORT_LABELS: dict[str, str] = {
    "driver_performance": "DRV",
    "constructor_performance": "CON",
    "head_to_head": "H2H",
    "race_and_circuit_facts": "RAC",
    "qualifying_and_grid": "QUA",
    "pit_stops_and_strategy": "PIT",
    "season_and_history": "SEA",
    "retirements_and_dnfs": "DNF",
    "podium_prediction": "POD",
    "out_of_scope": "OOS",
    "rephrase": "REP",
}


def load_test_set(path: Path = TEST_SET_PATH) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if len(data) < 50:
        raise ValueError(f"Expected >= 50 test items, found {len(data)}")
    return data


def build_confusion_matrix(
    y_true: list[str], y_pred: list[str], pred_labels: list[str]
) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {
        true_lbl: {pred_lbl: 0 for pred_lbl in pred_labels}
        for true_lbl in ALL_LABELS
    }
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix


def print_confusion_matrix(
    title: str, matrix: dict[str, dict[str, int]], pred_labels: list[str]
) -> None:
    print(f"\n=== {title} ===")
    header = "True \\ Pred | " + " ".join(f"{SHORT_LABELS[lbl]:>4}" for lbl in pred_labels)
    print(header)
    print("-" * len(header))
    for true_lbl in ALL_LABELS:
        row_counts = " ".join(
            f"{matrix[true_lbl][pred_lbl]:>4}" for pred_lbl in pred_labels
        )
        print(f"{SHORT_LABELS[true_lbl]:<11} | {row_counts}")

    print("\nLegend:")
    legend_items = [f"{SHORT_LABELS[lbl]}={lbl}" for lbl in pred_labels]
    print("  " + ", ".join(legend_items))


def compute_metrics(
    name: str,
    test_items: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    include_rephrase_col: bool = False,
) -> dict[str, Any]:
    y_true = [item["expected_intent"] for item in test_items]
    y_pred = [pred["predicted"] for pred in predictions]
    pred_labels = ALL_LABELS + (["rephrase"] if include_rephrase_col else [])

    total = len(test_items)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    rephrased = sum(1 for p in y_pred if p == "rephrase")
    answered = total - rephrased

    strict_acc = correct / total if total else 0.0
    answered_acc = correct / answered if answered else 0.0

    per_intent: dict[str, dict[str, Any]] = {}
    for lbl in ALL_LABELS:
        lbl_total = sum(1 for t in y_true if t == lbl)
        lbl_correct = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        per_intent[lbl] = {
            "correct": lbl_correct,
            "total": lbl_total,
            "accuracy": round(lbl_correct / lbl_total, 4) if lbl_total else 0.0,
        }

    matrix = build_confusion_matrix(y_true, y_pred, pred_labels)
    errors = [
        {
            "id": item["id"],
            "question": item["question"],
            "expected": item["expected_intent"],
            "predicted": pred["predicted"],
            "confidence": pred.get("confidence"),
            "top_scores": pred.get("top_scores"),
        }
        for item, pred in zip(test_items, predictions)
        if item["expected_intent"] != pred["predicted"]
    ]

    return {
        "classifier": name,
        "total": total,
        "correct": correct,
        "rephrased": rephrased,
        "strict_accuracy": round(strict_acc, 4),
        "answered_accuracy": round(answered_acc, 4),
        "per_intent": per_intent,
        "confusion_matrix": matrix,
        "errors": errors,
    }


def evaluate_rule(test_items: list[dict[str, Any]]) -> dict[str, Any]:
    clf = RuleIntentClassifier()
    start = time.perf_counter()
    preds: list[dict[str, Any]] = []
    for item in test_items:
        intent, conf = clf.classify(item["question"], allow_followup=False)
        preds.append(
            {
                "predicted": intent.value if intent is not None else "rephrase",
                "confidence": conf,
            }
        )
    elapsed_ms = (time.perf_counter() - start) * 1000
    summary = compute_metrics("rule_based", test_items, preds, include_rephrase_col=False)
    summary["total_inference_ms"] = round(elapsed_ms, 2)
    summary["avg_latency_ms"] = round(elapsed_ms / len(test_items), 3)
    return summary


def evaluate_neural(test_items: list[dict[str, Any]]) -> dict[str, Any]:
    clf = NeuralIntentClassifier()
    start = time.perf_counter()
    preds: list[dict[str, Any]] = []
    for item in test_items:
        res = clf.classify(item["question"], allow_followup=False)
        predicted = (
            "rephrase"
            if res.needs_rephrase or res.intent is None
            else res.intent.value
        )
        preds.append(
            {
                "predicted": predicted,
                "confidence": res.confidence,
                "top_scores": [
                    (i.value, round(s, 3)) for i, s in (res.top_scores or [])
                ],
            }
        )
    elapsed_ms = (time.perf_counter() - start) * 1000
    summary = compute_metrics("neural_embedding", test_items, preds, include_rephrase_col=True)
    summary["total_inference_ms"] = round(elapsed_ms, 2)
    summary["avg_latency_ms"] = round(elapsed_ms / len(test_items), 3)
    return summary


def print_report(summary: dict[str, Any], include_rephrase_col: bool) -> None:
    print(f"\n============================================================")
    print(f"Classifier: {summary['classifier']}")
    print(f"============================================================")
    print(
        f"Strict Accuracy  : {summary['correct']}/{summary['total']} "
        f"({summary['strict_accuracy'] * 100:.2f}%)"
    )
    if include_rephrase_col:
        answered = summary["total"] - summary["rephrased"]
        print(
            f"Answered Accuracy: {summary['correct']}/{answered} "
            f"({summary['answered_accuracy'] * 100:.2f}%) "
            f"[Rephrased: {summary['rephrased']}]"
        )
    print(f"Avg Latency      : {summary['avg_latency_ms']} ms/query")

    print("\nPer-Intent Accuracy:")
    for lbl, stats in summary["per_intent"].items():
        print(
            f"  {lbl:<25}: {stats['correct']}/{stats['total']} "
            f"({stats['accuracy'] * 100:.1f}%)"
        )

    pred_labels = ALL_LABELS + (["rephrase"] if include_rephrase_col else [])
    print_confusion_matrix(
        f"Confusion Matrix ({summary['classifier']})",
        summary["confusion_matrix"],
        pred_labels,
    )

    if summary["errors"]:
        print(f"\nMisclassified / Rephrased Items ({len(summary['errors'])}):")
        for err in summary["errors"]:
            extra = f" | top3={err['top_scores']}" if err.get("top_scores") else ""
            print(
                f"  [#{err['id']}] expected={err['expected']} -> "
                f"pred={err['predicted']}{extra}\n"
                f"         Q: {err['question']}"
            )
    else:
        print("\nNo misclassifications.")


def main() -> None:
    test_items = load_test_set()
    print(f"Loaded {len(test_items)} labeled questions from {TEST_SET_PATH}")

    rule_summary = evaluate_rule(test_items)
    neural_summary = evaluate_neural(test_items)

    print_report(rule_summary, include_rephrase_col=False)
    print_report(neural_summary, include_rephrase_col=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {"rule_based": rule_summary, "neural_embedding": neural_summary},
            f,
            indent=2,
        )
    print(f"\nSaved evaluation report to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()