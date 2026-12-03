# Integration layer: the ONLY place the UI calls other members' code (Member 4)
"""
Every call from the Streamlit UI to preprocessing / retrieval / prediction /
LLM goes through this file. Each function uses the real implementation when it
exists and otherwise falls back to a clearly-labelled stand-in, so the UI runs
before everyone is done. `STATUS` records which one was used (shown in the sidebar).

Contract expected from the other members (names used below):

  Member 1  preprocessing.pipeline.run_preprocessing(user_message, cached_intent, cached_entities)
                -> PreprocessResult   (entities found in THIS message only)
            preprocessing.pipeline.check_required_slots(intent, entities) -> str | None
  Member 2  retrieval.retriever.retrieve(intent, entities) -> RetrievalResult
            prediction.feature_specs.FEATURE_SPECS : list[FeatureSpec]
            prediction.feature_builder.compute_prefill(driver_id, race_id) -> dict[str, Any]
            prediction.explainer.explain_prediction(feature_values, defaulted_fields,
                driver_id, race_id) -> PredictionBundle
  Member 3  llm.client.AVAILABLE_MODELS : list[str]
            llm.grounded_qa.answer_with_models(question, retrieval, entities, model_ids,
                prompt_mode) -> DualModelResponse
            llm.prediction_narrator.narrate(bundle, model_id) -> ExplanationResponse

Until `run_preprocessing` exists, the current `PreprocessingPipeline` is used
unchanged: a NEW instance per message (sharing one extractor), so its own
follow-up memory is always empty and the session cache stays the only cache.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from typing import Any, Callable, Optional

from app import dev_fixtures
from shared.intents import Intent
from shared.schemas import (
    DualModelResponse,
    ExplanationResponse,
    ExtractedEntities,
    FeatureSpec,
    ModelResponse,
    PredictionBundle,
    PreprocessResult,
    RetrievalResult,
    SessionCacheState,
)

API_ERROR = "API connection error"
NO_DATA_MSG = "The knowledge graph has no data for that question."

# component -> "real" | "stub (<reason>)"; shown in the sidebar
STATUS: dict[str, str] = {}


def _optional(module: str, attr: str, component: str) -> Optional[Any]:
    """Return module.attr if it is implemented, else None (and record why)."""
    try:
        mod = importlib.import_module(module)
    except Exception as exc:  # missing package or a teammate's module failing to import
        STATUS[component] = f"stub ({type(exc).__name__}: {exc})"
        return None
    obj = getattr(mod, attr, None)
    STATUS[component] = "real" if obj is not None else f"stub ({module}.{attr} not implemented yet)"
    return obj


# ---------------------------------------------------------------------------
# Member 1 – preprocessing
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_extractor():
    """One EntityExtractor for the whole app (loads the CSV lookup tables once)."""
    from preprocessing.entity_extractor import EntityExtractor
    return EntityExtractor()


def _norm(text: str) -> str:
    from preprocessing.entity_extractor import _normalize
    return _normalize(text)


def _resolve_option(reply: str, options: list[str]) -> Optional[dict[str, Any]]:
    """'Michael' / 'Michael Schumacher' / '1' -> the matching option's driver entry."""
    reply_n = _norm(reply)
    if not reply_n:
        return None
    if reply_n.isdigit() and 1 <= int(reply_n) <= len(options):
        matches = [options[int(reply_n) - 1]]
    else:
        matches = [o for o in options if reply_n in _norm(o) or _norm(o) in reply_n]
    if len(matches) != 1:
        return None
    return get_extractor().driver_full_names.get(_norm(matches[0]))


def preprocess(
    message: str, state: SessionCacheState, intent_override: Optional[Intent] = None
) -> PreprocessResult:
    """Run Member 1's preprocessing on ONE message (no follow-up merging here)."""
    pending = state.pending_clarification

    # A reply to "Which Schumacher do you mean?" is matched against the parked options
    if pending is not None and pending.clarification_type == "ambiguous_entity" and pending.ambiguous_options:
        try:
            chosen = _resolve_option(message, pending.ambiguous_options)
        except Exception:
            chosen = None
        if chosen is not None:
            return PreprocessResult(raw_message=message, intent=None,
                                    entities=ExtractedEntities(drivers=[chosen]), is_followup=True)

    run_preprocessing = _optional("preprocessing.pipeline", "run_preprocessing", "Preprocessing")
    if run_preprocessing is not None:
        result = run_preprocessing(message, cached_intent=state.last_intent, cached_entities=state.entities)
    else:
        from preprocessing.pipeline import PreprocessingPipeline
        STATUS["Preprocessing"] = "partial (entity extraction only, no intent classifier yet)"
        # Fresh pipeline per message => its internal memory never merges anything
        result = PreprocessingPipeline(extractor=get_extractor()).process(message)

    if intent_override is not None:  # Dev tool: stands in for the classifier on this message
        result.intent = intent_override
        result.is_followup = False
    return result


def check_slots() -> Optional[Callable[[Intent, ExtractedEntities], Optional[str]]]:
    return _optional("preprocessing.pipeline", "check_required_slots", "Required-slot check")


def resolve_race(name: str, year: int) -> Optional[dict[str, Any]]:
    """Same Grand Prix in another season, using the extractor's race table."""
    try:
        return get_extractor().races.get((_norm(name), year))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Member 2 – retrieval
# ---------------------------------------------------------------------------

def retrieve(intent: Intent, entities: ExtractedEntities) -> RetrievalResult:
    real = _optional("retrieval.retriever", "retrieve", "Retrieval")
    if real is not None:
        return real(intent, entities)
    return dev_fixtures.sample_retrieval(intent, entities)


def is_stub(component: str) -> bool:
    return not STATUS.get(component, "").startswith("real")


# ---------------------------------------------------------------------------
# Member 3 – LLM answers
# ---------------------------------------------------------------------------

def available_models() -> list[str]:
    models = _optional("llm.client", "AVAILABLE_MODELS", "LLM models")
    return list(models) if models else list(dev_fixtures.DEV_MODELS)


def _fmt_value(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def rows_to_text(retrieval: RetrievalResult, max_rows: int = 10) -> str:
    """Deterministic reading of the retrieved rows (used when the LLM call fails)."""
    if retrieval.is_empty or not retrieval.rows:
        return NO_DATA_MSG
    lines = ["From the knowledge graph:"]
    for row in retrieval.rows[:max_rows]:
        lines.append("- " + ", ".join(f"{k}: {_fmt_value(v)}" for k, v in row.items()))
    if len(retrieval.rows) > max_rows:
        lines.append(f"- … and {len(retrieval.rows) - max_rows} more rows")
    if retrieval.scope_note:
        lines.append(f"\n_Scope: {retrieval.scope_note}_")
    return "\n".join(lines)


def answer(
    question: str,
    entities: ExtractedEntities,
    retrieval: RetrievalResult,
    model_ids: list[str],
    prompt_mode: str = "few_shot",
) -> DualModelResponse:
    """Both selected models answer the same question from the same retrieved rows."""
    if retrieval.is_empty:
        # No rows -> never ask the LLM to fill the gap
        return DualModelResponse(prompt="", prompt_mode=prompt_mode,
                                 responses=[ModelResponse(model_id=m, answer=NO_DATA_MSG) for m in model_ids])

    real = _optional("llm.grounded_qa", "answer_with_models", "LLM answers")
    if real is not None:
        try:
            dual = real(question, retrieval, entities, model_ids, prompt_mode)
            for r in dual.responses:  # Guarantee the fallback wording whenever a call failed
                if r.error:
                    r.error = API_ERROR
                    r.answer = r.answer or rows_to_text(retrieval)
            return dual
        except Exception:
            pass  # Reported to the user only as "API connection error"
    fallback = rows_to_text(retrieval)
    return DualModelResponse(prompt="", prompt_mode=prompt_mode,
                             responses=[ModelResponse(model_id=m, answer=fallback, error=API_ERROR) for m in model_ids])


# ---------------------------------------------------------------------------
# Member 2 – prediction
# ---------------------------------------------------------------------------

def feature_specs() -> list[FeatureSpec]:
    specs = _optional("prediction.feature_specs", "FEATURE_SPECS", "Feature specs")
    return list(specs) if specs else list(dev_fixtures.DEV_FEATURE_SPECS)


def data_prefill(driver_id: Optional[int], race_id: Optional[int]) -> dict[str, Any]:
    """Leakage-safe pre-race values computed from the M1 CSVs for a known driver+race."""
    if driver_id is None or race_id is None:
        return {}
    real = _optional("prediction.feature_builder", "compute_prefill", "Feature builder")
    if real is None:
        return {}
    try:
        return dict(real(driver_id, race_id) or {})
    except Exception:
        return {}


def predict_and_explain(
    features: dict[str, Any],
    defaulted: list[str],
    driver: Optional[dict[str, Any]],
    race: Optional[dict[str, Any]],
) -> PredictionBundle:
    real = _optional("prediction.explainer", "explain_prediction", "Prediction")
    driver_id = driver["driverId"] if driver else None
    race_id = race.get("raceId") if race else None
    if real is not None:
        return real(features, defaulted, driver_id, race_id)
    return dev_fixtures.sample_bundle(
        features, defaulted,
        driver["name"] if driver else "",
        f"{race['year']} {race['name']}" if race else "",
    )


def contributions_to_text(bundle: PredictionBundle) -> str:
    """Deterministic explanation used when the narrator call fails."""
    def fmt(cs):
        return ", ".join(f"{c.feature} = {_fmt_value(c.value)} ({c.contribution:+.2f})" for c in cs) or "none"
    lines = [
        f"The model gives a {bundle.probability:.0%} podium probability "
        f"(threshold {bundle.threshold:.0%}), so it predicts **{bundle.predicted_class}**.",
        f"- Pushed the probability up: {fmt(bundle.positive_contributions)}",
        f"- Pushed the probability down: {fmt(bundle.negative_contributions)}",
        "These are what the model relies on, not causes of a podium.",
    ]
    if bundle.pre_race_kg_facts:
        lines.append("- Pre-race facts: " + "; ".join(bundle.pre_race_kg_facts))
    return "\n".join(lines)


def narrate(bundle: PredictionBundle, model_id: str) -> ExplanationResponse:
    real = _optional("llm.prediction_narrator", "narrate", "Prediction narrator")
    if real is not None:
        try:
            resp = real(bundle, model_id)
            if resp.error:
                resp.error = API_ERROR
                resp.explanation = resp.explanation or contributions_to_text(bundle)
            return resp
        except Exception:
            return ExplanationResponse(model_id=model_id, prompt="", explanation=contributions_to_text(bundle),
                                       error=API_ERROR)
    return dev_fixtures.sample_explanation(bundle, model_id, contributions_to_text(bundle))


# ---------------------------------------------------------------------------
# Lookups for the prediction form (driver / race pickers)
# ---------------------------------------------------------------------------

def driver_options() -> list[dict[str, Any]]:
    try:
        drivers = {d["driverId"]: d for d in get_extractor().driver_full_names.values()}
    except Exception:
        return []
    return sorted(drivers.values(), key=lambda d: d["name"])


def race_options(year: int) -> list[dict[str, Any]]:
    try:
        races = {r["raceId"]: r for (_, y), r in get_extractor().races.items() if y == year}
    except Exception:
        return []
    return sorted(races.values(), key=lambda r: r["raceId"])
