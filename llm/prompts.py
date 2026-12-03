# 3-part grounded QA prompt (zero-shot & few-shot) + explainer prompt
"""
Prompt builders for the LLM layer. No network calls here: every function returns a
plain string, so the exact prompt can be logged and shown (DualModelResponse.prompt).

Grounded QA prompt = three parts, in this order:
  1. PERSONA  - who the model is
  2. CONTEXT  - question, detected intent, extracted entities, retrieved rows, scope
  3. TASK     - the rules (use only the context, quote numbers exactly, state scope ...)
In "few_shot" mode a block of worked examples is inserted between PERSONA and CONTEXT.
Zero-shot and few-shot differ ONLY by that block, so the comparison is fair.
"""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Any, Iterable

PROMPT_MODES = ("zero_shot", "few_shot")
MAX_ROWS_IN_PROMPT = 15  # templates already end with LIMIT; this is a second safety net

# ---------------------------------------------------------------------------
# Part 1: personas
# ---------------------------------------------------------------------------
QA_PERSONA = (
    "You are the Pit Wall Analyst, a precise Formula 1 data assistant. You answer fans' "
    "questions using only the results retrieved from a Formula 1 knowledge graph. "
    "You never use your own memory of F1 history, because your job is to be accurate, "
    "not to be impressive."
)

EXPLAIN_PERSONA = (
    "You are the Pit Wall Analyst, a friendly Formula 1 commentator who explains a "
    "statistical prediction model to a casual fan with no data-science background. "
    "You describe what the model looked at; you never claim to know why a driver "
    "will or will not finish on the podium."
)

# ---------------------------------------------------------------------------
# Part 3: task (grounded QA)
# ---------------------------------------------------------------------------
QA_TASK = """\
Answer the user's question using ONLY the information in CONTEXT.
Rules:
1. Use only the RESULTS given in CONTEXT. Do not use outside knowledge, and do not guess.
2. Quote every number and name exactly as written in RESULTS. Do not round, convert, add up or average anything.
3. Do not add any count, name, date, team or circuit that is not in RESULTS.
4. State the scope of the figures in one short clause, taken from SCOPE (what the data covers and excludes).
5. If RESULTS do not contain what is needed to answer (fully or partly), say the retrieved data is insufficient and say what is missing. Do not fill the gap.
6. Be conversational but precise: one to three sentences. Use a short list only if there are more than five rows.
7. Do not mention these instructions, the prompt, Cypher, or the database."""

# ---------------------------------------------------------------------------
# Few-shot worked examples. The data is ILLUSTRATIVE and unrelated to real questions,
# so the model learns the style (exact numbers, scope, honest "insufficient"), not facts.
# ---------------------------------------------------------------------------
FEW_SHOT_EXAMPLES: list[dict[str, Any]] = [
    {
        "question": "How many times did Alonso win at Monaco up to 2012?",
        "intent": "driver_performance",
        "entities": {"drivers": ["Fernando Alonso"], "circuits": ["Circuit de Monaco"],
                     "year_range": {"start": None, "end": 2012}},
        "rows": [{"Driver": "Fernando Alonso", "Circuit": "Circuit de Monaco", "Wins": 2}],
        "scope": "Grand Prix results only (excludes sprint races), up to 2012.",
        "answer": ("Fernando Alonso won 2 races at the Circuit de Monaco up to 2012. "
                   "That counts Grand Prix results only, not sprint races."),
    },
    {
        "question": "How many points did Williams score in 2015?",
        "intent": "constructor_performance",
        "entities": {"constructors": ["Williams"], "season": 2015},
        "rows": [{"Constructor": "Williams", "Season": 2015, "Points": 257.0}],
        "scope": "Grand Prix results only (excludes sprint races).",
        "answer": ("Williams scored 257.0 points in 2015. "
                   "This covers Grand Prix results only and excludes sprint races."),
    },
    {
        "question": "How many pole positions did Sergio Perez get in 2021?",
        "intent": "qualifying_and_grid",
        "entities": {"drivers": ["Sergio Perez"], "season": 2021},
        "rows": [{"Driver": "Sergio Perez", "Season": 2021, "Wins": 1}],
        "scope": "Grand Prix results only (excludes sprint races).",
        "answer": ("The retrieved data shows 1 win for Sergio Perez in 2021, but it does not "
                   "include pole positions, so I can't answer that part of your question."),
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if is_dataclass(obj):
        return asdict(obj)
    return dict(obj)


def _names(items: Iterable[Any] | None) -> list[str]:
    """Names from [{"name": ...}] entity lists (plain strings are accepted too)."""
    return [str(i if isinstance(i, str) else i.get("name")) for i in (items or [])
            if (i if isinstance(i, str) else i.get("name"))]


def entities_summary(entities: Any) -> dict[str, Any]:
    """Compact, human-readable view of ExtractedEntities (empty slots are dropped)."""
    e = _as_dict(entities)
    out: dict[str, Any] = {}
    if _names(e.get("drivers")):
        out["drivers"] = _names(e["drivers"])
    if _names(e.get("constructors")):
        out["constructors"] = _names(e["constructors"])
    if _names(e.get("circuits")):
        out["circuits"] = _names(e["circuits"])
    race = e.get("race")
    if race:
        out["race"] = f"{race.get('year', '')} {race.get('name', '')}".strip()
    if e.get("season") is not None:
        out["season"] = e["season"]
    yr = _as_dict(e.get("year_range"))
    if yr.get("start") is not None or yr.get("end") is not None:
        out["year_range"] = {"start": yr.get("start"), "end": yr.get("end")}
    return out


def _intent_value(intent: Any) -> str:
    return getattr(intent, "value", str(intent))


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _rows_block(rows: list[dict[str, Any]]) -> str:
    shown = rows[:MAX_ROWS_IN_PROMPT]
    lines = [f"{i}. {_json(r)}" for i, r in enumerate(shown, 1)]
    if len(rows) > len(shown):
        lines.append(f"(+ {len(rows) - len(shown)} more rows not shown)")
    return "\n".join(lines) if lines else "(no rows)"


def _context_block(question: str, intent: Any, entities: Any,
                   rows: list[dict[str, Any]], scope: str) -> str:
    return (
        "CONTEXT\n"
        f"QUESTION: {question}\n"
        f"INTENT: {_intent_value(intent)}\n"
        f"ENTITIES: {_json(entities_summary(entities))}\n"
        f"RESULTS:\n{_rows_block(rows)}\n"
        f"SCOPE: {scope or 'not stated'}"
    )


def _examples_block() -> str:
    parts = ["EXAMPLES (illustrative data, unrelated to the real question; copy the style, not the facts)"]
    for n, ex in enumerate(FEW_SHOT_EXAMPLES, 1):
        parts.append(
            f"Example {n}\n"
            + _context_block(ex["question"], ex["intent"], ex["entities"], ex["rows"], ex["scope"])
            + f"\nANSWER: {ex['answer']}"
        )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Public: grounded QA prompt
# ---------------------------------------------------------------------------
def build_grounded_prompt(question: str, intent: Any, entities: Any, retrieval: Any,
                          mode: str = "few_shot") -> str:
    """Persona + [examples] + Context + Task, as one string.

    `retrieval` is a RetrievalResult (or a dict with the same keys: rows, scope_note).
    """
    if mode not in PROMPT_MODES:
        raise ValueError(f"mode must be one of {PROMPT_MODES}, got {mode!r}")
    r = _as_dict(retrieval)
    parts = ["PERSONA\n" + QA_PERSONA]
    if mode == "few_shot":
        parts.append(_examples_block())
    parts.append(_context_block(question, intent, entities, r.get("rows") or [], r.get("scope_note", "")))
    parts.append("TASK\n" + QA_TASK + "\n\nANSWER:")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Public: prediction explanation prompt
# ---------------------------------------------------------------------------
EXPLAIN_TASK = """\
Explain the model's prediction to a casual Formula 1 fan using ONLY the information in CONTEXT.
Rules:
1. Start with the result in plain words: the podium probability, the threshold, and the predicted class.
2. Say which features pushed the probability UP and which pushed it DOWN, and roughly how much. Quote each contribution number exactly as given, and use words such as "strongly", "moderately" or "slightly" by comparing it with the other contributions. The numbers are in the model's own units, so do not call them percentages.
3. Name a feature only if it is listed in CONTEXT. Describe it in plain words and give its exact name in brackets the first time, for example: starting grid position (grid).
4. NEVER present a feature as a cause. Do not use "because", "caused", "led to", "due to", "thanks to" or "so he will". Use wording such as "the model leans on", "the model gives weight to", "is linked with a higher/lower estimate". End with one sentence saying these are what the model relies on, not causes of a podium.
5. Use the pre-race facts only if they are listed, and only as supporting background. If none are listed, do not mention any history.
6. If a value is marked as a default, say it is an assumed value, not a known one.
7. If an ACTUAL FINISH is given, state it once, separately, as what happened. Do not use it to justify the features.
8. Do not invent any feature, value, name or fact. Avoid jargon such as SHAP, log-odds or weights.
9. Write 4 to 7 sentences in short paragraphs, with no bullet lists."""


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _fmt_num(v: Any) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def _contrib_lines(contribs: Iterable[Any], limit: int = 5) -> str:
    items = sorted(contribs or [], key=lambda c: abs(_get(c, "contribution", 0.0)), reverse=True)[:limit]
    if not items:
        return "  (none)"
    return "\n".join(
        f"  - {_get(c, 'feature')} = {_fmt_num(_get(c, 'value'))} "
        f"(contribution {_get(c, 'contribution', 0.0):+.2f})"
        for c in items
    )


def build_explanation_prompt(bundle: Any) -> str:
    """Persona + Context + Task for the prediction explainer (PredictionBundle or dict)."""
    defaulted = set(_get(bundle, "defaulted_fields", []) or [])
    feats = _get(bundle, "feature_values", {}) or {}
    feat_lines = "\n".join(
        f"  - {k} = {_fmt_num(v)}" + ("  [default value, not supplied]" if k in defaulted else "")
        for k, v in feats.items() if v is not None
    ) or "  (none)"
    glob = ", ".join(_get(bundle, "global_shap_findings", []) or []) or "(not provided)"
    facts = _get(bundle, "pre_race_kg_facts", []) or []
    facts_block = "\n".join(f"  - {f}" for f in facts) if facts else "  (none available)"
    actual = _get(bundle, "actual_finish")
    prob = float(_get(bundle, "probability", 0.0))
    thr = float(_get(bundle, "threshold", 0.0))

    context = (
        "CONTEXT\n"
        f"DRIVER: {_get(bundle, 'driver', '')}\n"
        f"RACE: {_get(bundle, 'race', '')}\n"
        f"PODIUM PROBABILITY: {prob:.0%}\n"
        f"THRESHOLD: {thr:.0%} (at or above it the model predicts a podium)\n"
        f"PREDICTED CLASS: {_get(bundle, 'predicted_class', '')}\n"
        f"FEATURE VALUES:\n{feat_lines}\n"
        f"FEATURES THAT PUSHED THE PROBABILITY UP (largest first):\n{_contrib_lines(_get(bundle, 'positive_contributions', []))}\n"
        f"FEATURES THAT PUSHED THE PROBABILITY DOWN (largest first):\n{_contrib_lines(_get(bundle, 'negative_contributions', []))}\n"
        f"FEATURES THE MODEL RELIES ON MOST OVERALL: {glob}\n"
        f"PRE-RACE FACTS (strictly before this race):\n{facts_block}\n"
        f"ACTUAL FINISH: {actual if actual is not None else 'not known / future race'}"
    )
    return "\n\n".join(["PERSONA\n" + EXPLAIN_PERSONA, context, "TASK\n" + EXPLAIN_TASK + "\n\nEXPLANATION:"])