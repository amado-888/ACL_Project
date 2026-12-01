# Pre-filled/manual form, input validation, SHAP/LIME plot + explanation
"""
Prediction view (Member 4).

Two ways in:
  * From the chat: a podium-prediction message fills the driver, race and any
    pre-race details it mentioned. Every other field gets a default and is shown
    in GRAY until the user edits it.
  * Manual: the user picks values directly. Fields start empty; "Fill empty
    fields with defaults" fills the rest (in gray).

Input guidance and limits (two layers):
  1. In the browser: each number box has the valid min/max from the feature
     spec, so an out-of-range number can't be committed; the range is shown in
     the placeholder and the help tooltip.
  2. On Predict: every value is re-checked (app/form_validation.py). Anything
     missing or out of range is refused with a message and NO probability.
A chat-supplied value outside the range is not clamped: the field is left
empty and the user is told why.
"""

from __future__ import annotations

from typing import Any, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app import backend
from app.form_validation import range_text, validate_features
from app.navigation import chat_page
from app.session_cache import consume_prefill, set_active_view
from shared.schemas import ExtractedEntities, FeatureSpec

VERSION_KEY = "pv_version"        # Bumped whenever values are filled programmatically (fresh widget keys)
BASE_KEY = "pv_base"              # Values the widgets start from: {"features": {...}, "driver_id", "season", "race_id"}
DEFAULTED_KEY = "pv_defaulted"    # {feature: default value} for values the user did not supply
RESULT_KEY = "pv_result"
NOTE_KEY = "pv_note"
GRAY = "#9e9e9e"


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------

def _init() -> None:
    ss = st.session_state
    ss.setdefault(VERSION_KEY, 0)
    ss.setdefault(BASE_KEY, {"features": {}, "driver_id": None, "season": None, "race_id": None})
    ss.setdefault(DEFAULTED_KEY, {})


def _wkey(name: str) -> str:
    return f"pv_{name}_v{st.session_state[VERSION_KEY]}"


def _bump() -> None:
    st.session_state[VERSION_KEY] += 1
    st.session_state.pop(RESULT_KEY, None)


def _current(name: str, base_value: Any = None) -> Any:
    """Current widget value if it has been rendered this version, else the base value."""
    return st.session_state.get(_wkey(name), base_value)


def _in_range(spec: FeatureSpec, value: Any) -> bool:
    if value is None or spec.dtype == "category":
        return True
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return (spec.min_val is None or v >= spec.min_val) and (spec.max_val is None or v <= spec.max_val)


def _defaults_for(specs: list[FeatureSpec], driver_id: Optional[int], race_id: Optional[int]) -> dict[str, Any]:
    """Data-computed pre-race values when available (Member 2), else each spec's default."""
    computed = backend.data_prefill(driver_id, race_id)
    return {s.name: computed.get(s.name, s.default) for s in specs}


def apply_chat_prefill(prefill: ExtractedEntities, specs: list[FeatureSpec]) -> None:
    """Fill the form from the chat hand-off: user-supplied values normal, the rest gray."""
    driver = prefill.drivers[0] if prefill.drivers else None
    race = prefill.race if prefill.race and prefill.race.get("raceId") else None
    season = (prefill.race or {}).get("year") or prefill.season

    spec_names = {s.name for s in specs}
    supplied = {k: v for k, v in prefill.pre_race_features.items() if k in spec_names}
    ignored = sorted(set(prefill.pre_race_features) - spec_names)

    defaults = _defaults_for(specs, driver["driverId"] if driver else None, race["raceId"] if race else None)
    features = {**defaults, **supplied}
    st.session_state[BASE_KEY] = {
        "features": features,
        "driver_id": driver["driverId"] if driver else None,
        "season": season,
        "race_id": race["raceId"] if race else None,
    }
    st.session_state[DEFAULTED_KEY] = {k: v for k, v in defaults.items() if k not in supplied}

    filled = (["driver"] if driver else []) + (["race"] if race else []) + sorted(supplied)
    note = "Filled from your chat message: " + (", ".join(filled) if filled else "nothing specific") + "."
    if ignored:
        note += f" Mentioned but not used by the model: {', '.join(ignored)}."
    if prefill.race and not race:
        note += f" No race found for {prefill.race.get('year')} {prefill.race.get('name')}."
    st.session_state[NOTE_KEY] = note
    _bump()


def _fill_defaults(specs: list[FeatureSpec]) -> None:
    """Button callback: fill only the empty fields, mark them as defaults."""
    base = st.session_state[BASE_KEY]
    driver_id = _current("driver", base["driver_id"])
    race_id = _current("race", base["race_id"])
    defaults = _defaults_for(specs, driver_id, race_id)

    features, defaulted = {}, dict(st.session_state[DEFAULTED_KEY])
    for s in specs:
        cur = _current(f"feat_{s.name}", base["features"].get(s.name))
        if cur is None or not _in_range(s, cur):
            features[s.name] = defaults[s.name]
            defaulted[s.name] = defaults[s.name]
        else:
            features[s.name] = cur
    st.session_state[BASE_KEY] = {"features": features, "driver_id": driver_id,
                                  "season": _current("season", base["season"]), "race_id": race_id}
    st.session_state[DEFAULTED_KEY] = defaulted
    _bump()


def _clear_form() -> None:
    st.session_state[BASE_KEY] = {"features": {}, "driver_id": None, "season": None, "race_id": None}
    st.session_state[DEFAULTED_KEY] = {}
    st.session_state.pop(NOTE_KEY, None)
    _bump()


def _gray_fields(specs: list[FeatureSpec]) -> list[str]:
    """Fields still holding the default the app filled in (user hasn't changed them)."""
    base = st.session_state[BASE_KEY]["features"]
    defaulted = st.session_state[DEFAULTED_KEY]
    return [s.name for s in specs
            if s.name in defaulted and _current(f"feat_{s.name}", base.get(s.name)) == defaulted[s.name]]


def _inject_gray_css(names: list[str]) -> None:
    """The spec asks for defaulted fields in gray: style those widgets by their key class."""
    if not names:
        return
    rules = []
    for n in names:
        k = _wkey(f"feat_{n}")
        rules.append(f".st-key-{k} input, .st-key-{k} [data-baseweb='select'] * "
                     f"{{ color: {GRAY} !important; font-style: italic; }}")
        rules.append(f".st-key-{k} label p {{ color: {GRAY} !important; font-style: italic; }}")
    st.html(f"<style>{' '.join(rules)}</style>")


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------

def _feature_input(spec: FeatureSpec, base_value: Any) -> Any:
    label = spec.label + (f" ({spec.unit})" if spec.unit else "")
    help_text = f"{spec.help_text} Valid range: {range_text(spec)}."
    key = _wkey(f"feat_{spec.name}")

    if spec.dtype == "category":
        idx = spec.options.index(base_value) if base_value in spec.options else None
        return st.selectbox(label, spec.options, index=idx, key=key, help=help_text, placeholder="Choose…",
                            format_func=lambda o: {0: "No", 1: "Yes"}.get(o, str(o)))

    # A value from the chat that is out of range is NOT clamped: leave the box
    # empty and say why (the widget would reject it anyway).
    rejected = base_value is not None and not _in_range(spec, base_value)
    start = None if rejected else base_value

    if spec.dtype == "int":
        value = st.number_input(
            label, key=key, help=help_text, placeholder=range_text(spec), step=1, format="%d",
            min_value=int(spec.min_val) if spec.min_val is not None else None,
            max_value=int(spec.max_val) if spec.max_val is not None else None,
            value=int(start) if start is not None else None,
        )
    else:
        value = st.number_input(
            label, key=key, help=help_text, placeholder=range_text(spec), step=0.1, format="%.2f",
            min_value=float(spec.min_val) if spec.min_val is not None else None,
            max_value=float(spec.max_val) if spec.max_val is not None else None,
            value=float(start) if start is not None else None,
        )
    if rejected and value is None:
        st.caption(f":red[:material/error: {base_value} is outside the valid range "
                   f"({range_text(spec)}). Enter a valid value.]")
    return value


def _driver_race_inputs(base: dict[str, Any]) -> tuple[Optional[dict], Optional[dict]]:
    drivers = backend.driver_options()
    by_id = {d["driverId"]: d for d in drivers}
    c1, c2, c3 = st.columns([2, 1, 2])

    with c1:
        ids = [d["driverId"] for d in drivers]
        idx = ids.index(base["driver_id"]) if base["driver_id"] in ids else None
        driver_id = st.selectbox("Driver", ids, index=idx, key=_wkey("driver"),
                                 format_func=lambda i: by_id[i]["name"], placeholder="Choose a driver…",
                                 help="Used for the actual finish and the knowledge-graph facts.")
    with c2:
        season = st.number_input("Season", value=base["season"], min_value=1950, max_value=2030, step=1,
                                 key=_wkey("season"), placeholder="e.g. 2024")
    with c3:
        races = backend.race_options(int(season)) if season else []
        r_by_id = {r["raceId"]: r for r in races}
        rids = list(r_by_id)
        ridx = rids.index(base["race_id"]) if base["race_id"] in rids else None
        race_id = st.selectbox("Race", rids, index=ridx, key=_wkey("race"),
                               format_func=lambda i: r_by_id[i]["name"],
                               placeholder="Choose a race…" if rids else "Pick a season first",
                               help="Used for the actual finish and the knowledge-graph facts.")

    return by_id.get(driver_id), r_by_id.get(race_id)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

def _render_result(result: dict[str, Any]) -> None:
    bundle = result["bundle"]
    expl = result["explanation"]

    st.subheader(f"{bundle.driver} · {bundle.race}")
    if result.get("stub"):
        st.warning("The real Milestone 1 model is not wired in yet. These numbers are fake.",
                   title="Dev stub", icon=":material/science:")

    with st.container(horizontal=True):
        st.metric("Podium probability", f"{bundle.probability:.1%}", border=True,
                  icon=":material/emoji_events:")
        st.metric("Predicted class", bundle.predicted_class, border=True, icon=":material/flag:")
        st.metric("Decision threshold", f"{bundle.threshold:.2f}", border=True, icon=":material/tune:")
        st.metric("Actual finish", f"P{bundle.actual_finish}" if bundle.actual_finish else "Unknown",
                  border=True, icon=":material/sports_score:")
    if bundle.defaulted_fields:
        st.caption(":material/info: Scored with default values for: " + ", ".join(bundle.defaulted_fields))

    left, right = st.columns(2)
    with left.container(border=True, height="stretch"):
        st.markdown("**What this prediction relied on**")
        if bundle.explanation_plot is not None:
            st.pyplot(bundle.explanation_plot, width="stretch")
        else:
            st.caption("No explanation plot was returned.")
    with right.container(border=True, height="stretch"):
        st.markdown("**Explanation**")
        st.badge(expl.model_id, icon=":material/smart_toy:", color="gray")
        if expl.error:
            st.error(backend.API_ERROR, icon=":material/cloud_off:")
        st.markdown(expl.explanation)
        if not expl.error and expl.latency_ms:
            st.caption(f"{expl.latency_ms:.0f} ms · {expl.input_tokens} in / {expl.output_tokens} out tokens")

    with st.expander("Contributions, global importance and graph facts", icon=":material/insights:"):
        rows = [{"direction": "up", "feature": c.feature, "value": c.value, "contribution": c.contribution}
                for c in bundle.positive_contributions]
        rows += [{"direction": "down", "feature": c.feature, "value": c.value, "contribution": c.contribution}
                 for c in bundle.negative_contributions]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Local feature contributions")
        if bundle.global_shap_findings:
            st.markdown("**Most important features overall (Milestone 1 SHAP):** "
                        + ", ".join(bundle.global_shap_findings))
        if bundle.pre_race_kg_facts:
            st.markdown("**Pre-race knowledge-graph facts:**")
            for f in bundle.pre_race_kg_facts:
                st.markdown(f"- {f}")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def render() -> None:
    set_active_view("prediction")
    _init()
    specs = backend.feature_specs()

    prefill = consume_prefill()
    if prefill is not None:
        apply_chat_prefill(prefill, specs)

    st.title("Podium prediction", icon=":material/emoji_events:")
    st.caption("Runs the saved Milestone 1 model on one driver's pre-race situation and explains the result. "
               "Contributions show what the model relied on, not what causes a podium.")
    if backend.is_stub("Feature specs"):
        st.warning("Placeholder feature list and ranges until prediction/feature_specs.py exists.",
                   title="Dev stub", icon=":material/science:")
    if st.session_state.get(NOTE_KEY):
        st.success(st.session_state[NOTE_KEY], icon=":material/forum:")

    base = st.session_state[BASE_KEY]
    gray = _gray_fields(specs)
    _inject_gray_css(gray)

    with st.container(border=True):
        st.markdown("**:material/person: Driver and race**")
        driver, race = _driver_race_inputs(base)

    with st.container(border=True):
        st.markdown("**:material/tune: Pre-race features**")
        if gray:
            st.caption(":gray[*Gray, italic values are defaults you did not provide. Edit any of them.*]")
        values: dict[str, Any] = {}
        cols = st.columns(2)
        for i, spec in enumerate(specs):
            with cols[i % 2]:
                values[spec.name] = _feature_input(spec, base["features"].get(spec.name))

    with st.container(horizontal=True, vertical_alignment="bottom"):
        predict = st.button("Predict", type="primary", icon=":material/play_arrow:", key="pv_predict")
        st.button("Fill empty fields with defaults", icon=":material/auto_fix_high:", key="pv_fill",
                  on_click=_fill_defaults, args=(specs,))
        st.button("Clear form", icon=":material/clear_all:", on_click=_clear_form, key="pv_clear")
        back = st.button("Back to chat", icon=":material/arrow_back:", key="pv_back")
        narr_model = st.selectbox("Explanation model", backend.available_models(), key="pv_narrator_model",
                                  width=260)
    if back:
        st.switch_page(chat_page())

    if predict:
        clean, errors = validate_features(values, specs)
        if errors:
            st.session_state.pop(RESULT_KEY, None)
            st.error("\n".join(f"- {m}" for m in errors.values()), title="Can't predict yet. Fix these fields:",
                     icon=":material/error:")
        else:
            defaulted = _gray_fields(specs)
            with st.spinner("Scoring and explaining…"):
                try:
                    bundle = backend.predict_and_explain(clean, defaulted, driver, race)
                    explanation = backend.narrate(bundle, narr_model)
                except Exception as exc:
                    st.session_state.pop(RESULT_KEY, None)
                    st.error(f"Prediction failed: {exc}", icon=":material/error:")
                    return
            old = st.session_state.get(RESULT_KEY)
            if old is not None and old["bundle"].explanation_plot is not None:
                plt.close(old["bundle"].explanation_plot)
            st.session_state[RESULT_KEY] = {"bundle": bundle, "explanation": explanation,
                                            "stub": backend.is_stub("Prediction")}

    if st.session_state.get(RESULT_KEY):
        _render_result(st.session_state[RESULT_KEY])
