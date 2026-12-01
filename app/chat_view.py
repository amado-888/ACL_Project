# Chat thread, dual-model side-by-side comparison, cache display
"""
Chat view (Member 4).

Per message:
  preprocess (Member 1, this message only)
    -> session_cache.process_turn (merge with cache / clarify / refuse / route)
    -> retrieve (Member 2) -> two models answer the same rows (Member 3)
    -> render + log once per model
A podium-prediction message stores the pre-fill and switches to the prediction page.
"""

from __future__ import annotations

from typing import Any, Optional

import streamlit as st

from app import backend
from app.navigation import prediction_page
from app.session_cache import (
    TurnDecision,
    add_message,
    cache_summary,
    get_cache,
    get_history,
    process_turn,
    reset_session,
    set_active_view,
    set_cache,
)
from app.subgraph_viz import render_trace
from shared.intents import Intent
from shared.logger import log_turn

QUEUED_KEY = "queued_message"
MODEL_KEYS = ("model_a", "model_b")
INTENT_OVERRIDE_KEY = "dev_intent_override"
CLEAR_OVERRIDE_KEY = "dev_clear_override"

AVATARS = {"user": ":material/person:", "assistant": ":material/sports_motorsports:"}
EXAMPLES = [
    "How many podiums did Leclerc get in 2022?",
    "Who won the 2019 German Grand Prix?",
    "How reliable was Williams between 2014 and 2021?",
    "Predict Norris at the 2024 Miami Grand Prix",
]
NO_CLASSIFIER_HINT = (
    "\n\n:gray[No intent classifier is connected yet. For testing, pick an intent under "
    "**Dev tools** in the sidebar, then send the message again.]"
)


# ---------------------------------------------------------------------------
# Turn handling
# ---------------------------------------------------------------------------

def _log(message: str, d: TurnDecision, answer: str, *, model: str = "-", retrieval=None, resp=None,
         prompt: Optional[str] = None) -> None:
    state = get_cache()
    log_turn(
        session_id=state.session_id,
        turn_id=state.turn_id,
        user_message=message,
        intent=d.intent.value if d.intent else None,
        entities=d.entities.to_dict(),
        template=retrieval.template_name if retrieval else None,
        cypher=retrieval.cypher if retrieval else None,
        retrieved_results={"params": retrieval.params, "rows": retrieval.rows} if retrieval else None,
        prompt=prompt,
        answer=answer,
        model=model,
        latency_ms=resp.latency_ms if resp else 0.0,
        input_tokens=resp.input_tokens if resp else 0,
        output_tokens=resp.output_tokens if resp else 0,
        error=resp.error if resp else None,
    )


def handle_message(message: str) -> None:
    """Process one user message end to end and append the results to the thread."""
    add_message("user", message)
    state = get_cache()

    override = st.session_state.get(INTENT_OVERRIDE_KEY)
    if override:
        st.session_state[CLEAR_OVERRIDE_KEY] = True  # One message only, so follow-ups behave normally
    try:
        pre = backend.preprocess(message, state, Intent(override) if override else None)
    except Exception as exc:  # A teammate's module crashing must not kill the chat
        add_message("assistant", f"Preprocessing failed: {exc}", kind="notice")
        return

    new_state, d = process_turn(state, pre, check_slots=backend.check_slots(), resolve_race=backend.resolve_race)
    set_cache(new_state)
    st.session_state["last_decision"] = d

    if d.action == "clarify":
        text = d.message
        no_classifier = backend.STATUS.get("Preprocessing", "").startswith("partial")
        if d.clarification_type == "rephrase" and no_classifier:
            text += NO_CLASSIFIER_HINT
        add_message("assistant", text, kind="clarification", options=d.ambiguous_options)
        _log(message, d, d.message)
        return

    if d.action == "refuse":
        add_message("assistant", d.message, kind="refusal")
        _log(message, d, d.message)
        return

    if d.action == "predict":
        text = "Opening the podium prediction with the details from your message filled in."
        add_message("assistant", text, kind="notice", decision=d)
        _log(message, d, text)
        st.switch_page(prediction_page())

    # Grounded QA
    try:
        retrieval = backend.retrieve(d.intent, d.entities)
    except Exception as exc:
        add_message("assistant", f"Retrieval failed: {exc}", kind="notice")
        return

    models = [m for m in (st.session_state.get(k) for k in MODEL_KEYS) if m]
    with st.spinner("Querying the knowledge graph and both models…"):
        dual = backend.answer(message, d.entities, retrieval, models)

    add_message("assistant", "", kind="answer", decision=d, retrieval=retrieval, dual=dual,
                stub=backend.is_stub("Retrieval"))
    for resp in dual.responses:
        _log(message, d, resp.answer, model=resp.model_id, retrieval=retrieval, resp=resp, prompt=dual.prompt)


def _queue(message: str) -> None:
    st.session_state[QUEUED_KEY] = message


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _render_answer(entry: dict[str, Any]) -> None:
    d: TurnDecision = entry["decision"]
    retrieval = entry["retrieval"]
    dual = entry["dual"]

    if d.carried_slots:
        prefix = "Follow-up: reused" if d.is_followup else "Reused"
        st.caption(f":material/history: {prefix} **{', '.join(d.carried_slots)}** from the cache")

    cols = st.columns(len(dual.responses) or 1)
    for col, resp in zip(cols, dual.responses):
        with col.container(border=True, height="stretch"):
            st.badge(resp.model_id, icon=":material/smart_toy:", color="gray")
            if resp.error:
                st.error(backend.API_ERROR, icon=":material/cloud_off:")
            st.markdown(resp.answer)
            if not resp.error and (resp.latency_ms or resp.input_tokens):
                st.caption(f"{resp.latency_ms:.0f} ms · {resp.input_tokens} in / {resp.output_tokens} out tokens")

    render_trace(retrieval, d.intent, d.entities, d.carried_slots, stub=entry.get("stub", False))


def _render_entry(i: int, entry: dict[str, Any], is_last: bool) -> None:
    kind = entry.get("kind", "text")
    if kind == "answer":
        _render_answer(entry)
    elif kind == "refusal":
        st.markdown(f":material/block: {entry['content']}")
    elif kind == "clarification":
        st.markdown(f":material/help: {entry['content']}")
        options = entry.get("options") or []
        if options and is_last:  # Only the latest question is clickable
            with st.container(horizontal=True):
                for j, opt in enumerate(options):
                    st.button(opt, key=f"opt_{i}_{j}", on_click=_queue, args=(opt,), icon=":material/person:")
    elif kind == "notice":
        st.caption(f":material/info: {entry['content']}")
    else:
        st.markdown(entry["content"])


def render_history() -> None:
    history = get_history()
    for i, entry in enumerate(history):
        role = entry["role"]
        with st.chat_message(role, avatar=AVATARS.get(role)):
            _render_entry(i, entry, is_last=i == len(history) - 1)


def render_empty_state() -> None:
    with st.container(border=True):
        st.markdown("**Try asking**")
        st.caption("Every answer comes from the knowledge graph. Follow-ups like "
                   "\"And in 2020?\" reuse the driver or team you asked about.")
        with st.container(horizontal=True):
            for k, ex in enumerate(EXAMPLES):
                st.button(ex, key=f"example_{k}", on_click=_queue, args=(ex,), icon=":material/lightbulb:")


def render_sidebar() -> None:
    state = get_cache()
    sb = st.sidebar

    with sb.container(border=True):
        st.markdown("**:material/smart_toy: Compare two models**")
        models = backend.available_models()
        a = st.selectbox("Model A", models, index=0, key=MODEL_KEYS[0])
        others = [m for m in models if m != a] or models
        if st.session_state.get(MODEL_KEYS[1]) not in others:
            st.session_state.pop(MODEL_KEYS[1], None)  # Model A took B's model: reset B
        st.selectbox("Model B", others, index=0, key=MODEL_KEYS[1])

    with sb.container(border=True):
        st.markdown("**:material/memory: Entity cache**")
        summary = cache_summary(state)
        if summary:
            st.table({"Slot": list(summary.keys()), "Value": [str(v) for v in summary.values()]},
                     alt="Entities remembered from earlier turns")
        else:
            st.caption("Empty. Ask a question to fill it.")

        d: Optional[TurnDecision] = st.session_state.get("last_decision")
        if d is not None and d.action in ("retrieve", "predict"):
            if d.carried_slots:
                st.caption(":material/history: Last turn reused: **" + ", ".join(d.carried_slots) + "**")
            if d.replaced_slots:
                st.caption(":material/edit: Last turn set: **" + ", ".join(d.replaced_slots) + "**")
        if state.pending_clarification is not None:
            st.caption(":material/help: Waiting for your answer to the last question.")
        st.caption(f"Session `{state.session_id}` · turn {state.turn_id}")

        if st.button("New chat", icon=":material/restart_alt:", width="stretch", key="new_chat"):
            reset_session()
            st.session_state.pop("last_decision", None)
            st.rerun()


def render_dev_tools() -> None:
    """TEMPORARY: lets the chat be tested before Member 1's intent classifier exists."""
    if st.session_state.pop(CLEAR_OVERRIDE_KEY, False):
        st.session_state[INTENT_OVERRIDE_KEY] = ""  # Reset before the widget is drawn
    with st.sidebar.expander("Dev tools", icon=":material/science:", expanded=True):
        st.selectbox(
            "Force intent for the next message",
            [""] + [i.value for i in Intent],
            key=INTENT_OVERRIDE_KEY,
            format_func=lambda v: v or "Use the classifier",
            help="Stands in for Member 1's classifier on one message, then resets. "
                 "Send follow-ups ('And in 2020?') without it so they keep the cached intent.",
        )
        if backend.STATUS:
            st.caption("Component status")
            for comp, s in backend.STATUS.items():
                color = "green" if s.startswith("real") else "orange"
                st.markdown(f":{color}[●] **{comp}**: {s}")


def render() -> None:
    set_active_view("chat")
    st.title("F1 Graph-RAG assistant", icon=":material/sports_motorsports:")
    st.caption("Answers come only from the Formula 1 knowledge graph. Two models answer side by side.")

    render_dev_tools()
    render_sidebar()

    message = st.chat_input("Ask about drivers, teams, races, circuits… or ask for a podium prediction", key="chat_box")
    queued = st.session_state.pop(QUEUED_KEY, None)
    if queued and not message:
        message = queued
    if message:
        handle_message(message)
        st.rerun()  # Re-render so the sidebar cache reflects this turn

    if not get_history():
        render_empty_state()
    render_history()
