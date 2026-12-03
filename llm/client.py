# Unified wrapper for 3+ models (Groq / OpenRouter) + error handling
"""
One function, `call_model`, talks to every model we compare.

Groq and OpenRouter both expose an OpenAI-compatible /chat/completions endpoint,
so a single `requests` code path covers all of them. To add a model, add one
entry to MODELS (and a provider to PROVIDERS if it is a new service).

Contract with the rest of the project (see app/backend.py):
  * AVAILABLE_MODELS : list[str]
  * call_model(...)  -> shared.schemas.ModelResponse
Any failure (missing key, timeout, HTTP error, bad JSON) is reported as
error == "API connection error". This module never raises to the caller.
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, Optional

import requests

from shared import config  # noqa: F401  (importing it loads .env into os.environ)
from shared.schemas import ModelResponse

API_ERROR = "API connection error"

# provider -> endpoint + name of the environment variable holding its key
PROVIDERS: dict[str, dict[str, str]] = {
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "key_env": "GROQ_API_KEY",
    },
    "openrouter": {
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "key_env": "OPENROUTER_API_KEY",
    },
}

# model id -> provider + metadata used in the report (family / size) + extra request params.
# Mixed families and sizes on purpose: the assignment asks for that.
# NOTE: free-tier model ids change; run `python -m llm.client` to check each one still works.
MODELS: dict[str, dict[str, Any]] = {
    # Llama 3.x on Groq is Enterprise-only now (404 on free keys), so we use the
    # free-tier models below: two OpenAI GPT-OSS sizes + one Alibaba Qwen model.
    "openai/gpt-oss-120b": {
        "provider": "groq", "family": "GPT-OSS", "size": "120B",
        # reasoning model: reasoning tokens count toward max_tokens, so give it room
        "max_tokens": 1500,
        "extra": {"reasoning_effort": "low"},
    },
    "openai/gpt-oss-20b": {
        "provider": "groq", "family": "GPT-OSS", "size": "20B",
        "max_tokens": 1500,
        "extra": {"reasoning_effort": "low"},
    },
    "qwen/qwen3.8-27b": {  # preview model on Groq: may be withdrawn at short notice
        "provider": "groq", "family": "Qwen", "size": "27B",
        "max_tokens": 1500,
    },
}

AVAILABLE_MODELS: list[str] = list(MODELS)

# Developer-only diagnostics: the real reason of the last failure per model.
# The UI never shows this; users only ever see "API connection error".
LAST_ERROR_DETAIL: dict[str, str] = {}


def model_info(model_id: str) -> dict[str, Any]:
    """Family / size / provider of a model (handy for report tables)."""
    return dict(MODELS.get(model_id, {}))


def _failure(model_id: str, started: float) -> ModelResponse:
    return ModelResponse(
        model_id=model_id,
        answer="",
        latency_ms=(time.perf_counter() - started) * 1000,
        error=API_ERROR,
    )


def call_model(
    model_id: str,
    prompt: str,
    system: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    timeout: float = 30.0,
    retries: int = 1,
) -> ModelResponse:
    """Send one prompt to one model and return a ModelResponse (never raises)."""
    started = time.perf_counter()
    spec = MODELS.get(model_id)
    if spec is None:
        return _failure(model_id, started)

    provider = PROVIDERS[spec["provider"]]
    api_key = os.getenv(provider["key_env"])
    if not api_key:  # missing key -> same error as a failed call
        return _failure(model_id, started)

    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens or spec.get("max_tokens", 400),
        **spec.get("extra", {}),
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    for attempt in range(retries + 1):
        try:
            resp = requests.post(provider["url"], json=payload, headers=headers, timeout=timeout)
            if resp.status_code == 429 and attempt < retries:  # rate limited: wait once, retry
                time.sleep(2.0)
                continue
            if resp.status_code >= 400:
                LAST_ERROR_DETAIL[model_id] = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code != 429:  # retrying a 400/401/403/404 changes nothing
                    break
                if attempt >= retries:
                    break
                continue
            data = resp.json()
            text = (data["choices"][0]["message"].get("content") or "")
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            if not text:
                return _failure(model_id, started)
            usage = data.get("usage") or {}
            return ModelResponse(
                model_id=model_id,
                answer=text,
                latency_ms=(time.perf_counter() - started) * 1000,
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
            )
        except Exception as exc:  # network, JSON, missing fields ... all look the same to the user
            LAST_ERROR_DETAIL[model_id] = f"{type(exc).__name__}: {exc}"[:300]
            if attempt >= retries:
                break
            time.sleep(1.0)
    return _failure(model_id, started)


if __name__ == "__main__":
    # Smoke test: python -m llm.client   (run from the project root)
    for mid in AVAILABLE_MODELS:
        r = call_model(mid, "Reply with exactly the word: ready")
        status = "OK " if not r.error else "ERR"
        print(f"{status} {mid:28s} {r.latency_ms:7.0f} ms  "
              f"in={r.input_tokens} out={r.output_tokens}  {r.error or r.answer!r}")
        if r.error and mid in LAST_ERROR_DETAIL:
            print(f"     reason: {LAST_ERROR_DETAIL[mid]}")