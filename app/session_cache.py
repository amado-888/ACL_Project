# Session entity & intent cache, follow-up merging, clarifications
"""
Single source of truth for conversational state (Member 4).

The preprocessing pipeline only reports what the *current* message contains.
This module decides how that combines with what came before:

  * Follow-up (no new intent):  keep the cached intent and every cached slot,
    replace only the slots the new message names.
        "And in 2020?"        -> season replaced, driver/team kept
        "What about Norris?"  -> driver replaced, season kept
  * New question (new intent): start from the new message's entities. Subject
    slots (driver/team) are carried over only when the message refers back to
    them ("How many points did *he* score in 2019?").
  * Out-of-scope:              the cache is left untouched.
  * Clarification:             the partial question is parked in
    `pending_clarification`; the user's reply completes it.

The pure logic (`process_turn`, `merge_followup`, ...) has no Streamlit
dependency so it can be unit-tested; the `st.session_state` helpers at the
bottom import Streamlit lazily.
"""

from __future__ import annotations

import re
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from shared.intents import Intent
from shared.schemas import (
    ExtractedEntities,
    PreprocessResult,
    SessionCacheState,
    YearRange,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OUT_OF_SCOPE_MSG = (
    "Sorry, I don't have the knowledge to answer that. I can only answer "
    "questions about Formula 1 that my knowledge graph covers (drivers, teams, "
    "races, circuits, qualifying, pit stops, seasons and retirements), or "
    "predict a driver's podium chances."
)
REPHRASE_MSG = (
    "I'm not sure what you're asking. Could you rephrase it? For example: "
    "\"How many podiums did Leclerc get in 2022?\""
)

# Words that refer back to an earlier subject / place / time.
_SUBJECT_REF = re.compile(
    r"\b(he|him|his|she|her|hers|they|them|their|"
    r"same (?:driver|team)|that (?:driver|team)|the team)\b",
    re.IGNORECASE,
)
_PLACE_REF = re.compile(
    r"\b(there|same (?:race|circuit|track)|that (?:race|circuit|track|grand prix))\b",
    re.IGNORECASE,
)
_TIME_REF = re.compile(
    r"\b(same (?:year|season)|that (?:year|season))\b",
    re.IGNORECASE,
)

# Human-readable slot names (used for the "carried from cache" trace in the UI)
SLOT_DRIVERS = "drivers"
SLOT_CONSTRUCTORS = "constructors"
SLOT_CIRCUITS = "circuits"
SLOT_RACE = "race"
SLOT_SEASON = "season"
SLOT_YEAR_RANGE = "year_range"
SLOT_FEATURES = "pre_race_features"

# Optional hooks injected by the app (owned by other members, never imported here)
RaceResolver = Callable[[str, int], Optional[dict[str, Any]]]
"""(race name, year) -> race entry {"raceId", "name", "year"} or None."""
SlotChecker = Callable[[Intent, ExtractedEntities], Optional[str]]
"""(intent, merged entities) -> clarification message if a required slot is missing, else None."""


# ---------------------------------------------------------------------------
# Turn decision
# ---------------------------------------------------------------------------

Action = Literal["retrieve", "predict", "refuse", "clarify"]


@dataclass
class TurnDecision:
    """What the chat view should do with this message."""
    action: Action
    intent: Optional[Intent]
    entities: ExtractedEntities                     # Merged entities to pass to retrieval / prediction
    message: Optional[str] = None                   # Clarification or refusal text shown in the thread
    clarification_type: Optional[str] = None
    ambiguous_options: list[str] = field(default_factory=list)
    is_followup: bool = False
    carried_slots: list[str] = field(default_factory=list)   # Slots reused from the cache
    replaced_slots: list[str] = field(default_factory=list)  # Slots the new message overwrote


# ---------------------------------------------------------------------------
# Slot helpers
# ---------------------------------------------------------------------------

def _filled_slots(e: ExtractedEntities) -> set[str]:
    filled = set()
    if e.drivers:
        filled.add(SLOT_DRIVERS)
    if e.constructors:
        filled.add(SLOT_CONSTRUCTORS)
    if e.circuits:
        filled.add(SLOT_CIRCUITS)
    if e.race:
        filled.add(SLOT_RACE)
    if e.season is not None:
        filled.add(SLOT_SEASON)
    if e.year_range is not None and (e.year_range.start is not None or e.year_range.end is not None):
        filled.add(SLOT_YEAR_RANGE)
    if e.pre_race_features:
        filled.add(SLOT_FEATURES)
    return filled


def _dedupe(items: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    seen, out = set(), []
    for item in items:
        k = item.get(key, item.get("name"))
        if k not in seen:
            seen.add(k)
            out.append(item)
    return out


def _move_race_to_year(
    race: dict[str, Any], year: int, resolve_race: Optional[RaceResolver]
) -> Optional[dict[str, Any]]:
    """'Who won the 2019 German GP?' -> 'And in 2020?' => the 2020 German GP (if it exists)."""
    if race.get("year") == year:
        return race
    if resolve_race is not None:
        resolved = resolve_race(race["name"], year)
        if resolved is not None:
            return resolved
    # No such race that year (or no resolver): keep the name so retrieval returns
    # "no data" instead of silently answering about a different race.
    return {"raceId": None, "name": race["name"], "year": year}


# ---------------------------------------------------------------------------
# Merging
# ---------------------------------------------------------------------------

def merge_followup(
    cached: ExtractedEntities,
    new: ExtractedEntities,
    resolve_race: Optional[RaceResolver] = None,
    union_people: bool = False,
) -> tuple[ExtractedEntities, list[str], list[str]]:
    """
    Keep every cached slot and replace only the slots `new` names.

    Season, year range and race form one *time* slot: naming any of them
    replaces the others (a new season clears an old range and vice versa).
    `union_people=True` adds drivers/teams instead of replacing them (used when
    a clarification reply completes a partial question).

    Returns (merged, carried_slots, replaced_slots).
    """
    merged = deepcopy(cached)
    named = _filled_slots(new)
    replaced: list[str] = []

    # --- Subject / place slots ------------------------------------------------
    for slot, id_key in (
        (SLOT_DRIVERS, "driverId"),
        (SLOT_CONSTRUCTORS, "constructorId"),
        (SLOT_CIRCUITS, "circuitId"),
    ):
        new_val = getattr(new, slot)
        if not new_val:
            continue
        if union_people and slot != SLOT_CIRCUITS:
            setattr(merged, slot, _dedupe(getattr(merged, slot) + deepcopy(new_val), id_key))
        else:
            setattr(merged, slot, deepcopy(new_val))
        replaced.append(slot)

    # --- Time slot (race / season / year_range) --------------------------------
    if new.race:
        merged.race = deepcopy(new.race)
        merged.season = new.race.get("year", new.season)
        merged.year_range = None
        replaced.append(SLOT_RACE)
    elif SLOT_SEASON in named:
        merged.season = new.season
        merged.year_range = None
        if merged.race:
            merged.race = _move_race_to_year(merged.race, new.season, resolve_race)
        replaced.append(SLOT_SEASON)
    elif SLOT_YEAR_RANGE in named:
        merged.year_range = deepcopy(new.year_range)
        merged.season = None
        merged.race = None
        replaced.append(SLOT_YEAR_RANGE)

    # --- Pre-race features: update only the keys the message gave ---------------
    if new.pre_race_features:
        merged.pre_race_features = {**merged.pre_race_features, **new.pre_race_features}
        replaced.append(SLOT_FEATURES)

    carried = sorted(_filled_slots(merged) - set(replaced))
    return merged, carried, replaced


def merge_new_question(
    cached: ExtractedEntities, new: ExtractedEntities, raw_message: str
) -> tuple[ExtractedEntities, list[str]]:
    """
    A message with its own intent starts fresh. Earlier slots are reused only
    when the message explicitly refers back to them and doesn't name a new one:
      "he/his/they/the team"   -> driver / constructor
      "there/that race"        -> circuit / race
      "that year/same season"  -> season / year range
    Returns (entities, carried_slots).
    """
    result = deepcopy(new)
    carried: list[str] = []

    if _SUBJECT_REF.search(raw_message) and not (new.drivers or new.constructors):
        if cached.drivers:
            result.drivers = deepcopy(cached.drivers)
            carried.append(SLOT_DRIVERS)
        if cached.constructors:
            result.constructors = deepcopy(cached.constructors)
            carried.append(SLOT_CONSTRUCTORS)

    if _PLACE_REF.search(raw_message) and not (new.circuits or new.race):
        if cached.circuits:
            result.circuits = deepcopy(cached.circuits)
            carried.append(SLOT_CIRCUITS)
        if cached.race and new.season is None and new.year_range is None:
            result.race = deepcopy(cached.race)
            carried.append(SLOT_RACE)

    if _TIME_REF.search(raw_message) and new.season is None and new.year_range is None and not new.race:
        if cached.season is not None:
            result.season = cached.season
            carried.append(SLOT_SEASON)
        if cached.year_range is not None:
            result.year_range = deepcopy(cached.year_range)
            carried.append(SLOT_YEAR_RANGE)

    return result, carried


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def process_turn(
    state: SessionCacheState,
    pre: PreprocessResult,
    *,
    check_slots: Optional[SlotChecker] = None,
    resolve_race: Optional[RaceResolver] = None,
) -> tuple[SessionCacheState, TurnDecision]:
    """
    Combine the preprocessing result for one message with the session cache.

    Returns a *new* state (the input is not mutated) and the decision for the
    chat view. `check_slots` runs on the merged entities, so "How many points
    did he score in 2019?" is not asked "which driver?" when the cache has one.
    """
    state = deepcopy(state)
    state.turn_id += 1
    pending = state.pending_clarification

    # 1. Preprocessing itself needs to ask something (ambiguous name, unsure intent, ...)
    if pre.needs_clarification:
        parked = deepcopy(pre)
        if parked.intent is None and pending is not None:
            parked.intent = pending.intent          # Keep the question we were trying to answer
            parked.entities, _, _ = merge_followup(pending.entities, pre.entities, resolve_race, union_people=True)
        elif parked.intent is None or pre.is_followup:
            # e.g. "What about Schumacher?" -> park it on top of the cached slots
            parked.entities, _, _ = merge_followup(state.entities, pre.entities, resolve_race)
            if pre.clarification_type == "ambiguous_entity":
                # The ambiguous name replaces the cached driver(s); the reply adds the chosen one
                parked.entities.drivers = deepcopy(pre.entities.drivers)
            if parked.intent is None and pre.clarification_type != "rephrase":
                parked.intent = state.last_intent
        state.pending_clarification = parked if pre.clarification_type != "rephrase" else None
        return state, TurnDecision(
            action="clarify",
            intent=parked.intent,
            entities=deepcopy(pre.entities),
            message=pre.clarification_msg or REPHRASE_MSG,
            clarification_type=pre.clarification_type or "rephrase",
            ambiguous_options=list(pre.ambiguous_options),
        )

    # 2. Out of scope: refuse, leave cache untouched (a pending question is dropped)
    if pre.intent == Intent.OUT_OF_SCOPE:
        state.pending_clarification = None
        return state, TurnDecision(
            action="refuse",
            intent=Intent.OUT_OF_SCOPE,
            entities=deepcopy(state.entities),
            message=OUT_OF_SCOPE_MSG,
        )

    # 3. Work out the intent and the merged entities
    carried: list[str] = []
    replaced: list[str] = []
    is_followup = pre.is_followup or pre.intent is None

    if pending is not None and (pre.intent is None or pre.intent == pending.intent):
        # Reply to a clarification: complete the parked question
        intent = pending.intent
        entities, carried, replaced = merge_followup(
            pending.entities, pre.entities, resolve_race, union_people=True
        )
        is_followup = True
    elif is_followup:
        intent = pre.intent or state.last_intent
        entities, carried, replaced = merge_followup(state.entities, pre.entities, resolve_race)
    else:
        intent = pre.intent
        entities, carried = merge_new_question(state.entities, pre.entities, pre.raw_message)
        replaced = sorted(_filled_slots(pre.entities))

    state.pending_clarification = None

    if intent is None:
        # Nothing cached to fall back on: ask instead of guessing
        return state, TurnDecision(
            action="clarify",
            intent=None,
            entities=entities,
            message=REPHRASE_MSG,
            clarification_type="rephrase",
            is_followup=is_followup,
        )

    # 4. Required-slot check on the *merged* entities (hook from preprocessing)
    if check_slots is not None and intent not in (Intent.OUT_OF_SCOPE,):
        missing_msg = check_slots(intent, entities)
        if missing_msg:
            state.pending_clarification = PreprocessResult(
                raw_message=pre.raw_message,
                intent=intent,
                confidence=pre.confidence,
                entities=deepcopy(entities),
                is_followup=is_followup,
                needs_clarification=True,
                clarification_type="missing_entity",
                clarification_msg=missing_msg,
            )
            return state, TurnDecision(
                action="clarify",
                intent=intent,
                entities=entities,
                message=missing_msg,
                clarification_type="missing_entity",
                is_followup=is_followup,
                carried_slots=carried,
                replaced_slots=replaced,
            )

    # 5. Commit to the cache
    state.entities = deepcopy(entities)
    state.last_intent = intent

    if intent == Intent.PODIUM_PREDICTION:
        state.prefill_prediction = deepcopy(entities)
        state.active_view = "prediction"
        action: Action = "predict"
    else:
        action = "retrieve"

    return state, TurnDecision(
        action=action,
        intent=intent,
        entities=entities,
        is_followup=is_followup,
        carried_slots=carried,
        replaced_slots=replaced,
    )


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def _names(items: list[dict[str, Any]]) -> str:
    return ", ".join(i.get("name", "?") for i in items)


def _fmt_range(yr: Optional[YearRange]) -> Optional[str]:
    if yr is None or (yr.start is None and yr.end is None):
        return None
    return f"{yr.start or '…'}–{yr.end or '…'}"


def cache_summary(state: SessionCacheState) -> dict[str, Any]:
    """Flat, readable view of the cache for the sidebar (empty slots omitted)."""
    e = state.entities
    race = f"{e.race['year']} {e.race['name']}" if e.race else None
    summary = {
        "Intent": state.last_intent.value if state.last_intent else None,
        "Driver(s)": _names(e.drivers) or None,
        "Constructor(s)": _names(e.constructors) or None,
        "Circuit(s)": _names(e.circuits) or None,
        "Race": race,
        "Season": e.season,
        "Year range": _fmt_range(e.year_range),
        "Pre-race details": e.pre_race_features or None,
    }
    return {k: v for k, v in summary.items() if v is not None}


def entities_to_dict(e: ExtractedEntities) -> dict[str, Any]:
    """JSON-friendly entities (for logging / the trace)."""
    return e.to_dict()


# ---------------------------------------------------------------------------
# Streamlit session-state helpers (Streamlit imported lazily)
# ---------------------------------------------------------------------------

CACHE_KEY = "cache"
HISTORY_KEY = "history"


def _st():
    import streamlit as st
    return st


def new_state() -> SessionCacheState:
    return SessionCacheState(session_id=uuid.uuid4().hex[:8])


def init_session() -> None:
    """Create the cache and history once per browser session."""
    ss = _st().session_state
    if CACHE_KEY not in ss:
        ss[CACHE_KEY] = new_state()
    if HISTORY_KEY not in ss:
        ss[HISTORY_KEY] = []


def get_cache() -> SessionCacheState:
    init_session()
    return _st().session_state[CACHE_KEY]


def set_cache(state: SessionCacheState) -> None:
    _st().session_state[CACHE_KEY] = state


def get_history() -> list[dict[str, Any]]:
    init_session()
    return _st().session_state[HISTORY_KEY]


def add_message(role: Literal["user", "assistant"], content: str, kind: str = "text", **payload: Any) -> None:
    """
    Append one entry to the conversation thread.
    kind: "text" | "clarification" | "refusal" | "answer" | "notice"
    payload: anything the chat view needs to re-render it (responses, retrieval, decision, ...).
    """
    get_history().append({"role": role, "content": content, "kind": kind, **payload})


def set_active_view(view: Literal["chat", "prediction"]) -> None:
    state = get_cache()
    state.active_view = view


def consume_prefill() -> Optional[ExtractedEntities]:
    """Prediction view takes the chat hand-off once."""
    state = get_cache()
    prefill, state.prefill_prediction = state.prefill_prediction, None
    return prefill


def reset_session() -> None:
    """Clear cache + history (new session id)."""
    ss = _st().session_state
    ss[CACHE_KEY] = new_state()
    ss[HISTORY_KEY] = []
