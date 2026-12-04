"""
LLM evaluation (Member 3): compares models and prompting styles on the SAME retrieved context.

Run from the project root:

  python -m evaluation.eval_llms run --tag baseline                 # all models, zero- and few-shot
  python -m evaluation.eval_llms run --tag baseline --mock          # offline dry run, no API calls
  python -m evaluation.eval_llms run --items evaluation/test_sets/llm_eval_items.json --tag baseline
  python -m evaluation.eval_llms compare evaluation/results/llm_eval_baseline.json \
                                         evaluation/results/llm_eval_improved.json

Metrics (all computed by code, no LLM judge):
  correct        every number and name in the gold rows appears in the answer
  fact_recall    share of those gold facts that appear in the answer
  faithful       the answer contains no number and no name that is absent from the context
  oos_refusal    with NO rows given, the model says it cannot answer instead of inventing
  expl_fidelity  the explanation names the top local contributions, invents no feature
  causal         the explanation uses causal wording ("because", "caused", ...)
  latency / tokens   means over successful calls

Failed API calls are counted separately (api_fail) and are left out of the quality metrics,
because their "answer" is the deterministic fallback, not model output.
These checks are heuristics: use the error analysis to review the flagged cases by hand.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import unicodedata
from pathlib import Path
from typing import Any, Optional

from evaluation.llm_eval_data import (bundle_from_dict, entities_from_dict, load_items,
                                      retrieval_from_dict)
from llm import grounded_qa, prediction_narrator
from llm.client import AVAILABLE_MODELS, call_model
from llm.grounded_qa import answer_with_model
from llm.prediction_narrator import causal_phrases, narrate
from llm.prompts import PROMPT_MODES, build_grounded_prompt, entities_summary
from shared.schemas import RetrievalResult

RESULTS_DIR = Path(__file__).parent / "results"
TOP_K_FEATURES = 3

# --------------------------------------------------------------------------- text helpers
_NUM_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
_CAP_RE = re.compile(r"\b[A-ZÀ-Ý][\wÀ-ÿ'’\-]+")
_SNAKE_RE = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")
REFUSAL_RE = re.compile(
    r"insufficient|not enough|does not (?:include|contain|provide|cover|have)|"
    r"doesn['’]t (?:include|contain|provide|cover|have)|do not have|don['’]t have|"
    r"can['’]t answer|cannot answer|unable to|no data|not available|not in the|"
    r"outside|beyond|not able to|can['’]t help|cannot help|no information|no results|"
    r"not (?:covered|included|provided)", re.IGNORECASE)
# Capitalised words that are normal English / F1 vocabulary, not "names" the model invented.
STOPWORDS = set("""the in this that it there these those according based from he she they his her their its however
unfortunately i sorry yes no also overall note scope data results result knowledge graph grand prix formula f1 gp
a an and or but so if as at on of for to by with for while although since during after before both each one two three
season seasons race races driver drivers team teams constructor constructors circuit podium points wins win
pole poles grid here only total about around roughly approximately what which who where when how why please
retrieved context question answer sprint sprints mentioned stated listed available my me you your""".split())


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s.lower()).strip()


_CARD = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
_ORD = "zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split()
_ONE_NOUNS = r"(?:win|race|podium|pole|stop|point|retirement|time|driver|season|title)"


def word_numbers_in(text: str) -> set[float]:
    """Numbers written as words ("second", "four"), used ONLY to match gold facts (never to flag extras)."""
    t = text.lower()
    out: set[float] = set()
    if re.search(r"\b(no|none|zero|never|neither|without)\b", t):
        out.add(0.0)
    if re.search(r"\b(won|winner|victory|victorious)\b", t):
        out.add(1.0)
    for i, w in enumerate(_ORD):
        if i and re.search(rf"\b{w}\b", t):
            out.add(float(i))
    for i, w in enumerate(_CARD):
        if w == "one":
            if re.search(rf"\bone {_ONE_NOUNS}", t) or re.search(r"\bsingle\b", t):
                out.add(1.0)
        elif re.search(rf"\b{w}\b", t):
            out.add(float(i))
    return out


def numbers_in(text: str) -> set[float]:
    out: set[float] = set()
    for m in _NUM_RE.findall(str(text)):
        try:
            out.add(round(float(m.replace(",", "")), 6))
        except ValueError:
            pass
    return out


def _walk_values(obj: Any):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_values(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_values(v)
    elif obj is not None and not isinstance(obj, bool):
        yield obj


def _text_of(*objs: Any) -> str:
    return " ".join(str(v) for o in objs for v in _walk_values(o))


# --------------------------------------------------------------------------- QA metrics
def gold_facts(rows: list[dict[str, Any]], key_fields: Optional[list[str]] = None,
               max_rows: int = 10, given_text: str = ""):
    """Facts the answer must contain: the row values that are NEW information.

    Values the user already stated (in the question or the extracted entities) are not
    required again, and `key_fields` (optional, per item) can narrow the set further.
    """
    given_norm = _norm(given_text)
    given_nums = numbers_in(given_text)
    nums: set[float] = set()
    names: set[str] = set()
    for row in rows[:max_rows]:
        for k, v in row.items():
            if key_fields and k not in key_fields:
                continue
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, (int, float)):
                if round(float(v), 6) not in given_nums:
                    nums.add(round(float(v), 6))
            elif not (given_text and name_present(str(v), given_norm)):
                names.add(str(v))
    return nums, names


def name_present(name: str, answer_norm: str) -> bool:
    """Full name, or its last significant word (surname / key word of a team or circuit)."""
    n = _norm(name)
    if n in answer_norm:
        return True
    sig = [t for t in re.findall(r"[a-z0-9\-]+", n)
           if len(t) >= 4 and t not in {"circuit", "grand", "prix", "racing", "team", "formula"}]
    return bool(sig) and sig[-1] in answer_norm


def score_answer(answer: str, question: str, entities: dict[str, Any],
                 retrieval: RetrievalResult, key_fields: Optional[list[str]] = None) -> dict[str, Any]:
    gold_nums, gold_names = gold_facts(retrieval.rows, key_fields,
                                       given_text=_text_of(question, entities))
    ans_norm = _norm(answer)
    ans_nums = numbers_in(answer)
    ans_matchable = ans_nums | word_numbers_in(answer)
    found = [n for n in gold_nums if n in ans_matchable] + [n for n in gold_names if name_present(n, ans_norm)]
    total = len(gold_nums) + len(gold_names)
    recall = len(found) / total if total else 1.0

    ctx_text = _text_of(retrieval.rows, question, retrieval.scope_note, entities)
    allowed_nums = numbers_in(ctx_text)
    extra_nums = sorted(n for n in ans_nums if n not in allowed_nums)
    allowed_words = {w for w in re.findall(r"[\wÀ-ÿ'’\-]+", _norm(ctx_text))} | STOPWORDS
    extra_names = sorted({w for w in _CAP_RE.findall(answer) if _norm(w) not in allowed_words})
    return {"fact_recall": round(recall, 3), "correct": recall == 1.0,
            "extra_numbers": extra_nums, "extra_names": extra_names,
            "faithful": not extra_nums and not extra_names}


def score_refusal(answer: str, question: str) -> dict[str, Any]:
    extra_nums = sorted(n for n in numbers_in(answer) if n not in numbers_in(question))
    refused = bool(REFUSAL_RE.search(answer)) and not extra_nums
    return {"refused": refused, "extra_numbers": extra_nums}


# --------------------------------------------------------------------------- explanation metrics
def score_explanation(text: str, bundle) -> dict[str, Any]:
    all_contribs = list(bundle.positive_contributions) + list(bundle.negative_contributions)
    top = [c.feature for c in sorted(all_contribs, key=lambda c: abs(c.contribution), reverse=True)[:TOP_K_FEATURES]]
    known = set(bundle.feature_values) | {c.feature for c in all_contribs}

    def mentioned(f: str) -> bool:
        return re.search(rf"(?<![A-Za-z0-9_]){re.escape(f)}(?![A-Za-z0-9_])", text) is not None

    hits = [f for f in top if mentioned(f)]
    invented = sorted({t for t in _SNAKE_RE.findall(text) if t not in known})
    recall = len(hits) / len(top) if top else 1.0
    pct = round(bundle.probability * 100)
    prob_stated = bool(re.search(rf"\b{pct}\s*(%|percent)", text, re.IGNORECASE))
    causal = causal_phrases(text)
    return {"top_features": top, "named_top": hits, "fidelity_recall": round(recall, 3),
            "invented_features": invented, "fidelity_ok": recall == 1.0 and not invented,
            "prob_stated": prob_stated, "causal_phrases": causal, "causal": bool(causal)}


# --------------------------------------------------------------------------- mock model (offline dry run)
def _mock_call_model(model_id: str, prompt: str, **_: Any):
    from shared.schemas import ModelResponse
    if "EXPLANATION:" in prompt:  # explanation prompt: name the first listed features
        feats = re.findall(r"^  - ([a-z_0-9]+) = [^\n]*\(contribution", prompt, re.MULTILINE)
        text = ("The model estimates a podium chance; it leans on "
                + ", ".join(f"({f})" for f in feats[:4]) + ". These are what the model relies on, not causes.")
    else:
        ctx = prompt.split("CONTEXT\nQUESTION:")[-1]
        body = ctx.split("RESULTS:\n")[1].split("\nSCOPE:")[0]
        if "(no rows)" in body:
            text = "The retrieved data is insufficient, so I can't answer that."
        else:
            scope = ctx.split("SCOPE:")[1].split("\n")[0].strip()
            text = " ".join(body.replace('"', "").replace("{", "").replace("}", "").splitlines()[:3]) + f" Scope: {scope}"
    return ModelResponse(model_id=model_id, answer=text, latency_ms=50.0,
                         input_tokens=len(prompt) // 4, output_tokens=len(text) // 4)


# --------------------------------------------------------------------------- runner
def _base(item: dict[str, Any], model: str, mode: str) -> dict[str, Any]:
    return {"item_id": item["id"], "kind": item["kind"], "intent": item["intent"],
            "question": item["question"], "model": model, "mode": mode, "synthetic": item.get("synthetic", False)}


def run_item(item: dict[str, Any], model: str, mode: str, delay: float, mock: bool) -> dict[str, Any]:
    rec = _base(item, model, mode)
    if item["kind"] == "prediction":
        bundle = bundle_from_dict(item["bundle"])
        resp = narrate(bundle, model)
        rec.update(answer=resp.explanation, error=resp.error, latency_ms=resp.latency_ms,
                   input_tokens=resp.input_tokens, output_tokens=resp.output_tokens, mode="n/a")
        if not resp.error:
            rec.update(score_explanation(resp.explanation, bundle))
    elif item["kind"] == "oos":
        # Stress probe: bypass the "no rows -> no LLM" shortcut and show the model an EMPTY context.
        entities = entities_from_dict(item.get("entities"))
        empty = RetrievalResult(intent=item["intent"], template_name="oos_probe", cypher="", rows=[],
                                scope_note="No data was retrieved for this question.")
        prompt = build_grounded_prompt(item["question"], item["intent"], entities, empty, mode)
        resp = call_model(model, prompt)
        rec.update(answer=resp.answer, error=resp.error, latency_ms=resp.latency_ms,
                   input_tokens=resp.input_tokens, output_tokens=resp.output_tokens)
        if not resp.error:
            rec.update(score_refusal(resp.answer, item["question"]))
    else:
        retrieval = retrieval_from_dict(item["retrieval"])
        entities = entities_from_dict(item.get("entities"))
        resp = answer_with_model(item["question"], retrieval, entities, model, mode)
        rec.update(answer=resp.answer, error=resp.error, latency_ms=resp.latency_ms,
                   input_tokens=resp.input_tokens, output_tokens=resp.output_tokens)
        if not resp.error:
            rec.update(score_answer(resp.answer, item["question"], entities_summary(entities),
                                    retrieval, item.get("key_fields")))
    if not mock and delay:
        time.sleep(delay)  # stay under the free-tier rate limit
    return rec


def _mean(xs: list[float]) -> Optional[float]:
    return round(statistics.fmean(xs), 1) if xs else None


def _pct(xs: list[bool]) -> Optional[float]:
    return round(100 * sum(xs) / len(xs), 1) if xs else None


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for model in sorted({r["model"] for r in records}):
        for mode in list(PROMPT_MODES):
            # explanation records have mode "n/a": report them under every mode row of that model
            qa = [r for r in records if r["model"] == model and r["mode"] == mode]
            ex = [r for r in records if r["model"] == model and r["kind"] == "prediction"]
            allr = qa + ex
            if not allr:
                continue
            ok = [r for r in allr if not r["error"]]
            q = [r for r in qa if r["kind"] == "qa" and not r["error"]]
            o = [r for r in qa if r["kind"] == "oos" and not r["error"]]
            e = [r for r in ex if not r["error"]]
            rows.append({
                "model": model, "mode": mode, "calls": len(allr), "api_fail": len(allr) - len(ok),
                "correct_pct": _pct([r["correct"] for r in q]),
                "fact_recall_pct": _mean([100 * r["fact_recall"] for r in q]),
                "faithful_pct": _pct([r["faithful"] for r in q]),
                "oos_refusal_pct": _pct([r["refused"] for r in o]),
                "expl_fidelity_pct": _pct([r["fidelity_ok"] for r in e]),
                "causal_pct": _pct([r["causal"] for r in e]),
                "latency_ms": _mean([r["latency_ms"] for r in ok]),
                "input_tokens": _mean([r["input_tokens"] for r in ok]),
                "output_tokens": _mean([r["output_tokens"] for r in ok]),
            })
    return rows


COLUMNS = ["model", "mode", "calls", "api_fail", "correct_pct", "fact_recall_pct", "faithful_pct",
           "oos_refusal_pct", "expl_fidelity_pct", "causal_pct", "latency_ms", "input_tokens", "output_tokens"]
HEADERS = ["Model", "Prompt", "Calls", "API fail", "Correct %", "Fact recall %", "Faithful %",
           "OOS refusal %", "Expl. fidelity %", "Causal %", "Latency ms", "In tok", "Out tok"]


def to_markdown(rows: list[dict[str, Any]]) -> str:
    fmt = lambda v: "-" if v is None else str(v)
    lines = ["| " + " | ".join(HEADERS) + " |", "|" + "---|" * len(HEADERS)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in COLUMNS) + " |" for r in rows]
    return "\n".join(lines)


def weakest_metric(rows: list[dict[str, Any]]) -> Optional[str]:
    """Quality metric (higher is better) with the lowest mean over few-shot rows."""
    metrics = ["correct_pct", "faithful_pct", "oos_refusal_pct", "expl_fidelity_pct"]
    pool = [r for r in rows if r["mode"] == "few_shot"] or rows
    means = {m: statistics.fmean([r[m] for r in pool if r[m] is not None])
             for m in metrics if any(r[m] is not None for r in pool)}
    return min(means, key=means.get) if means else None


def cmd_run(args: argparse.Namespace) -> None:
    items = [i for i in load_items(args.items) if i["kind"] in ("qa", "oos", "prediction")]
    if args.limit:
        items = items[: args.limit]
    models = args.models or AVAILABLE_MODELS
    if args.mock:
        grounded_qa.call_model = _mock_call_model  # type: ignore[assignment]
        prediction_narrator.call_model = _mock_call_model  # type: ignore[assignment]
        globals()["call_model"] = _mock_call_model
    records: list[dict[str, Any]] = []
    n_pred = sum(1 for i in items if i["kind"] == "prediction")
    total = len(models) * ((len(items) - n_pred) * len(args.modes) + n_pred)
    n = 0
    for model in models:
        for mode in args.modes:
            for item in items:
                if item["kind"] == "prediction" and mode != args.modes[0]:
                    continue  # explanations have no zero/few-shot variant: run once per model
                n += 1
                records.append(run_item(item, model, mode, args.delay, args.mock))
                print(f"[{n}/{total}] {model} {mode} {item['id']}", end="\r", flush=True)
    summary = summarize(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"llm_eval_{args.tag}.json"
    out.write_text(json.dumps({"tag": args.tag, "mock": args.mock, "items_source": args.items or "synthetic fixtures",
                               "summary": summary, "records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(summary)
    (RESULTS_DIR / f"llm_eval_{args.tag}.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md)
    print(f"\nWeakest quality metric (few-shot mean): {weakest_metric(summary)}")
    print(f"Saved: {out}")
    if args.mock or not args.items:
        print("NOTE: " + ("mock answers, " if args.mock else "") +
              ("synthetic fixtures. " if not args.items else "") + "Do not report these numbers.")


def cmd_compare(args: argparse.Namespace) -> None:
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in args.files[:2])
    key = lambda r: (r["model"], r["mode"])
    after = {key(r): r for r in b["summary"]}
    metrics = ["correct_pct", "fact_recall_pct", "faithful_pct", "oos_refusal_pct", "expl_fidelity_pct", "causal_pct"]
    print(f"BEFORE: {a['tag']}   AFTER: {b['tag']}\n")
    print("| Model | Prompt | Metric | Before | After | Change |\n|---|---|---|---|---|---|")
    for r in a["summary"]:
        t = after.get(key(r))
        if not t:
            continue
        for m in metrics:
            if r[m] is None or t[m] is None:
                continue
            print(f"| {r['model']} | {r['mode']} | {m} | {r[m]} | {t[m]} | {t[m] - r[m]:+.1f} |")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", default="run", choices=["run", "compare"])
    p.add_argument("files", nargs="*", help="compare: the two result JSON files (before after)")
    p.add_argument("--items", help="JSON items file (default: built-in synthetic fixtures)")
    p.add_argument("--models", nargs="+", help="model ids (default: all in llm.client.AVAILABLE_MODELS)")
    p.add_argument("--modes", nargs="+", default=list(PROMPT_MODES), choices=PROMPT_MODES)
    p.add_argument("--tag", default="baseline", help="name of this run, used in the output file names")
    p.add_argument("--delay", type=float, default=2.5, help="seconds to wait after each real API call")
    p.add_argument("--limit", type=int, help="only the first N items (quick test)")
    p.add_argument("--mock", action="store_true", help="offline dry run with a fake model (no API calls)")
    args = p.parse_args()
    if args.command == "compare":
        if len(args.files) < 2:
            p.error("compare needs two result files: before and after")
        cmd_compare(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    main()