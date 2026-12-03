# Turns retrieved rows into grounded answers + raw-facts fallback
"""
Grounded question answering.

  answer_with_models(question, retrieval, entities, model_ids, prompt_mode)
      -> DualModelResponse     (live chat: two user-selected models, side by side)
  answer_with_model(question, retrieval, entities, model_id, prompt_mode)
      -> ModelResponse         (evaluation: one model at a time)

Rules enforced here:
  * Both models get the EXACT same prompt built from the EXACT same RetrievalResult.
  * Empty retrieval  -> "knowledge graph has no data" message, the LLM is NOT called.
  * Failed LLM call  -> error is exactly "API connection error" and the answer is a
    deterministic plain-text reading of the retrieved rows, so the user still sees the facts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from llm.client import API_ERROR, call_model
from llm.prompts import build_grounded_prompt
from shared.schemas import DualModelResponse, ExtractedEntities, ModelResponse, RetrievalResult

NO_DATA_MSG = "The knowledge graph has no data for that question."  # same wording as app/backend.py
MAX_FALLBACK_ROWS = 10


def _fmt_value(v: Any) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def rows_to_text(retrieval: RetrievalResult, max_rows: int = MAX_FALLBACK_ROWS) -> str:
    """Deterministic reading of the retrieved rows (no LLM involved)."""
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


def build_prompt(question: str, retrieval: RetrievalResult, entities: ExtractedEntities,
                 prompt_mode: str = "few_shot") -> str:
    return build_grounded_prompt(question, retrieval.intent, entities, retrieval, prompt_mode)


def _ask(model_id: str, prompt: str, retrieval: RetrievalResult) -> ModelResponse:
    """One LLM call + fallback wording when it fails. Never raises."""
    try:
        resp = call_model(model_id, prompt)
    except Exception:  # call_model should not raise, but the UI must never crash
        resp = ModelResponse(model_id=model_id, answer="", error=API_ERROR)
    if resp.error:
        resp.error = API_ERROR
        resp.answer = rows_to_text(retrieval)
    return resp


def answer_with_model(question: str, retrieval: RetrievalResult, entities: ExtractedEntities,
                      model_id: str, prompt_mode: str = "few_shot") -> ModelResponse:
    """Single-model answer (used by the evaluation scripts)."""
    if retrieval.is_empty or not retrieval.rows:
        return ModelResponse(model_id=model_id, answer=NO_DATA_MSG)
    return _ask(model_id, build_prompt(question, retrieval, entities, prompt_mode), retrieval)


def answer_with_models(question: str, retrieval: RetrievalResult, entities: ExtractedEntities,
                       model_ids: list[str], prompt_mode: str = "few_shot") -> DualModelResponse:
    """Live-chat answer: every selected model answers the same prompt (in parallel)."""
    if retrieval.is_empty or not retrieval.rows:
        # Never ask the LLM to fill the gap from its own knowledge.
        return DualModelResponse(
            prompt="", prompt_mode=prompt_mode,
            responses=[ModelResponse(model_id=m, answer=NO_DATA_MSG) for m in model_ids],
        )
    prompt = build_prompt(question, retrieval, entities, prompt_mode)
    with ThreadPoolExecutor(max_workers=max(1, len(model_ids))) as pool:
        responses = list(pool.map(lambda m: _ask(m, prompt, retrieval), model_ids))
    return DualModelResponse(prompt=prompt, prompt_mode=prompt_mode, responses=responses)