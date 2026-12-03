# Turns SHAP/LIME + pre-race KG facts into non-causal explanation
"""
Prediction narrator.

  narrate(bundle, model_id) -> ExplanationResponse

Takes Member 2's PredictionBundle, builds the explanation prompt, calls one model and
returns a plain-language, non-causal explanation. On "API connection error" the
explanation is a deterministic summary of the local contributions and pre-race facts,
so the Prediction View still shows something useful.

`causal_phrases(text)` is a small helper for the evaluation (causal-language flag).
"""
from __future__ import annotations

import re
from typing import Any

from llm.client import API_ERROR, call_model
from llm.prompts import build_explanation_prompt
from shared.schemas import ExplanationResponse, PredictionBundle

# Wording that presents a feature as a cause of the result (the assignment forbids it).
CAUSAL_PATTERNS = [
    r"\bbecause\b", r"\bcaused?\b", r"\bcausing\b", r"\bleads? to\b", r"\bled to\b",
    r"\bdue to\b", r"\bthanks to\b", r"\bresults? in\b", r"\bresulted in\b",
    r"\bis why\b", r"\bthe reason\b", r"\bexplains why\b", r"\bso he will\b", r"\bso she will\b",
]
_CAUSAL_RE = re.compile("|".join(CAUSAL_PATTERNS), re.IGNORECASE)


def causal_phrases(text: str) -> list[str]:
    """Causal-sounding phrases found in `text` (empty list = none found)."""
    return [m.group(0).lower() for m in _CAUSAL_RE.finditer(text or "")]


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _fmt(v: Any) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def _contribs(items: list[Any]) -> str:
    parts = [f"{_get(c, 'feature')} = {_fmt(_get(c, 'value'))} ({_get(c, 'contribution', 0.0):+.2f})"
             for c in sorted(items or [], key=lambda c: abs(_get(c, "contribution", 0.0)), reverse=True)]
    return ", ".join(parts) or "none"


def fallback_explanation(bundle: PredictionBundle) -> str:
    """Deterministic explanation (no LLM): the facts, still non-causal."""
    lines = [
        f"The model gives {_get(bundle, 'driver', 'this driver')} a "
        f"{_get(bundle, 'probability', 0.0):.0%} podium probability for the {_get(bundle, 'race', 'race')} "
        f"(threshold {_get(bundle, 'threshold', 0.0):.0%}), so it predicts "
        f"**{_get(bundle, 'predicted_class', '')}**.",
        f"- Pushed the probability up: {_contribs(_get(bundle, 'positive_contributions', []))}",
        f"- Pushed the probability down: {_contribs(_get(bundle, 'negative_contributions', []))}",
    ]
    defaulted = _get(bundle, "defaulted_fields", []) or []
    if defaulted:
        lines.append("- Assumed (default) values: " + ", ".join(defaulted))
    facts = _get(bundle, "pre_race_kg_facts", []) or []
    if facts:
        lines.append("- Pre-race facts: " + "; ".join(facts))
    lines.append("These are the things the model relies on, not causes of a podium.")
    return "\n".join(lines)


def narrate(bundle: PredictionBundle, model_id: str) -> ExplanationResponse:
    """Explain one prediction with one model. Never raises."""
    prompt = build_explanation_prompt(bundle)
    try:
        resp = call_model(model_id, prompt)
    except Exception:
        return ExplanationResponse(model_id=model_id, prompt=prompt,
                                   explanation=fallback_explanation(bundle), error=API_ERROR)
    if resp.error:
        return ExplanationResponse(
            model_id=model_id, prompt=prompt, explanation=fallback_explanation(bundle),
            latency_ms=resp.latency_ms, input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens, error=API_ERROR,
        )
    return ExplanationResponse(
        model_id=model_id, prompt=prompt, explanation=resp.answer,
        latency_ms=resp.latency_ms, input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
    )