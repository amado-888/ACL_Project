"""
Qualitative evaluation sheet: a 1-5 fluency rubric for two raters plus a causal-language flag,
covering the answers of EVERY compared model to 4 questions per intent (10 intents -> 40 items).

  python -m evaluation.generate_qual_sheet                         # newest evaluation/results/llm_eval_*.json
  python -m evaluation.generate_qual_sheet --results evaluation/results/llm_eval_baseline.json --mode few_shot

It prints every item with each model's answer, and writes evaluation/results/qualitative_sheet.csv
(open it in Excel). The script fills only the automatic columns; the two raters fill the scores by hand.

Fluency rubric (1-5):
  1 = hard to read or broken      2 = understandable but awkward      3 = acceptable, a bit stiff
  4 = clear and natural           5 = fluent, natural and well organised (reads like a good commentator)
Causal flag: write Y if the text presents a feature or fact as the CAUSE of a result
(the column causal_auto lists wording the script found; raters confirm or correct it).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

from llm.prediction_narrator import causal_phrases

RESULTS_DIR = Path(__file__).parent / "results"
COLUMNS = ["item_id", "intent", "question", "model", "answer", "causal_auto",
           "fluency_rater1", "fluency_rater2", "causal_flag_rater1", "causal_flag_rater2", "notes"]


def _latest_results() -> Path:
    files = sorted((p for p in RESULTS_DIR.glob("llm_eval_*.json")), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit("No evaluation results found. Run first:  python -m evaluation.eval_llms run --tag baseline")
    return files[-1]


def select_items(records: list[dict[str, Any]], mode: str, per_intent: int) -> "OrderedDict[str, list[str]]":
    """First `per_intent` distinct item ids of every intent, in the order they were evaluated."""
    chosen: "OrderedDict[str, list[str]]" = OrderedDict()
    for r in records:
        if r["mode"] not in (mode, "n/a"):
            continue
        ids = chosen.setdefault(r["intent"], [])
        if r["item_id"] not in ids and len(ids) < per_intent:
            ids.append(r["item_id"])
    return chosen


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", help="llm_eval_<tag>.json from eval_llms.py (default: the newest one)")
    p.add_argument("--mode", default="few_shot", choices=["zero_shot", "few_shot"],
                   help="which prompting style's answers to rate (default: few_shot)")
    p.add_argument("--per-intent", type=int, default=4)
    p.add_argument("--out", default=str(RESULTS_DIR / "qualitative_sheet.csv"))
    args = p.parse_args()

    path = Path(args.results) if args.results else _latest_results()
    data = json.loads(path.read_text(encoding="utf-8"))
    records = [r for r in data["records"] if not r.get("error")]
    skipped = len(data["records"]) - len(records)
    chosen = select_items(records, args.mode, args.per_intent)
    models = sorted({r["model"] for r in records})
    index = {(r["item_id"], r["model"], r["mode"] if r["mode"] != "n/a" else "n/a"): r for r in records}

    if data.get("mock") or "synthetic" in str(data.get("items_source", "")):
        print("WARNING: this run used mock answers and/or synthetic fixtures. Do not hand this sheet to raters.\n")
    print(__doc__.split("Fluency rubric")[1].split("Causal flag")[0].join(["Fluency rubric", ""]).strip())
    print(f"\nSource: {path.name} | prompt style: {args.mode} | models: {', '.join(models)}\n")

    rows: list[dict[str, Any]] = []
    n_items = 0
    for intent, ids in chosen.items():
        print("=" * 100 + f"\nINTENT: {intent}  ({len(ids)} items)\n" + "=" * 100)
        if len(ids) < args.per_intent:
            print(f"!! only {len(ids)} items available for this intent (need {args.per_intent})")
        for item_id in ids:
            n_items += 1
            question = next(r["question"] for r in records if r["item_id"] == item_id)
            print(f"\n[{item_id}] {question}")
            for model in models:
                rec = index.get((item_id, model, args.mode)) or index.get((item_id, model, "n/a"))
                if rec is None:
                    print(f"  - {model}: (no answer: the API call failed)")
                    continue
                print(f"  - {model}:\n      " + rec["answer"].replace("\n", "\n      "))
                rows.append({"item_id": item_id, "intent": intent, "question": question, "model": model,
                             "answer": rec["answer"], "causal_auto": "; ".join(causal_phrases(rec["answer"])),
                             "fluency_rater1": "", "fluency_rater2": "", "causal_flag_rater1": "",
                             "causal_flag_rater2": "", "notes": ""})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:  # utf-8-sig: Excel shows accents correctly
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{n_items} items x {len(models)} models = {len(rows)} rows written to {args.out}")
    if skipped:
        print(f"({skipped} failed API calls were left out of the sheet)")
    if n_items != 10 * args.per_intent:
        print(f"NOTE: the assignment expects {10 * args.per_intent} items (4 per intent, 10 intents); this sheet has {n_items}.")


if __name__ == "__main__":
    main()