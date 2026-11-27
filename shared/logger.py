import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from shared.config import PROJECT_ROOT
LOG_PATH = PROJECT_ROOT / "logs" / "turns.jsonl"

def log_turn(
    *,
    session_id: str,
    turn_id: int,
    user_message: str,
    intent: str,
    entities: dict[str, Any],
    template: Optional[str],
    cypher: Optional[str],
    retrieved_results: Any,
    prompt: Optional[str],
    answer: str,
    model: str,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    error: Optional[str] = None,
) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "turn_id": turn_id,
        "user_message": user_message,
        "intent": intent,
        "entities": entities,
        "template": template,
        "cypher": cypher,
        "retrieved_results": retrieved_results,
        "prompt": prompt,
        "answer": answer,
        "model": model,
        "latency_ms": round(latency_ms, 2),
        "token_counts": {
            "input": input_tokens,
            "output": output_tokens,
            "total": input_tokens + output_tokens,
        },
        "error": error,
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")