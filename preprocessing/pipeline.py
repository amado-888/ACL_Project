from copy import deepcopy
import re
from typing import Any, Literal, Optional, Union

from preprocessing.entity_extractor import EntityExtractor, ExtractionOutput
from preprocessing.intent_neural import NeuralIntentClassifier
from preprocessing.intent_rule import RuleIntentClassifier
from shared.intents import Intent
from shared.schemas import ExtractedEntities, PreprocessResult, YearRange


# Deployed classifier selected after 50-question evaluation (Qwen 0.6B @ min_margin=0.025)
DEFAULT_CLASSIFIER: Literal["neural", "rule"] = "neural"

# Pronouns indicating a follow-up that relies on cached entities even when a full question is asked
_PRONOUN_RE = re.compile(r"\b(?:he|him|his|she|her|they|them|their|there)\b", re.IGNORECASE)

# Module-level lazy singletons so CSVs and the Qwen model load only once per process
_EXTRACTOR: Optional[EntityExtractor] = None
_NEURAL_CLF: Optional[NeuralIntentClassifier] = None
_RULE_CLF: Optional[RuleIntentClassifier] = None


def _get_extractor() -> EntityExtractor:
    global _EXTRACTOR
    if _EXTRACTOR is None:
        _EXTRACTOR = EntityExtractor()
    return _EXTRACTOR


def _get_neural_classifier() -> NeuralIntentClassifier:
    global _NEURAL_CLF
    if _NEURAL_CLF is None:
        _NEURAL_CLF = NeuralIntentClassifier(
            model_name="Qwen/Qwen3-Embedding-0.6B",
            min_score=0.5,
            min_margin=0.025,
        )
    return _NEURAL_CLF


def _get_rule_classifier() -> RuleIntentClassifier:
    global _RULE_CLF
    if _RULE_CLF is None:
        _RULE_CLF = RuleIntentClassifier()
    return _RULE_CLF


def _coerce_intent(intent: Optional[Union[Intent, str]]) -> Optional[Intent]:
    if intent is None or isinstance(intent, Intent):
        return intent
    try:
        return Intent(intent)
    except ValueError:
        return None


def _coerce_entities(entities: Optional[Union[ExtractedEntities, dict[str, Any]]]) -> Optional[ExtractedEntities]:
    if entities is None or isinstance(entities, ExtractedEntities):
        return entities
    if isinstance(entities, dict):
        yr = entities.get("year_range")
        if isinstance(yr, dict):
            yr = YearRange(start=yr.get("start"), end=yr.get("end"))
        return ExtractedEntities(
            drivers=list(entities.get("drivers") or []),
            constructors=list(entities.get("constructors") or []),
            circuits=list(entities.get("circuits") or []),
            race=entities.get("race"),
            season=entities.get("season"),
            year_range=yr,
            pre_race_features=dict(entities.get("pre_race_features") or {}),
        )
    return None


def _has_any_entity(entities: ExtractedEntities) -> bool:
    return bool(
        entities.drivers
        or entities.constructors
        or entities.circuits
        or entities.race is not None
        or entities.season is not None
        or entities.year_range is not None
    )


def _preview_merged_entities(
    cached: Optional[ExtractedEntities],
    current: ExtractedEntities,
) -> ExtractedEntities:
    """
    Non-mutating preview merge used ONLY to validate required slots on follow-ups.
    Member 4's session_cache remains the single source of truth for actual cache updates.
    """
    if cached is None:
        return current

    merged = deepcopy(cached)
    if current.drivers:
        merged.drivers = deepcopy(current.drivers)
    if current.constructors:
        merged.constructors = deepcopy(current.constructors)
    if current.circuits:
        merged.circuits = deepcopy(current.circuits)
    if current.race is not None:
        merged.race = deepcopy(current.race)
    if current.season is not None:
        merged.season = current.season
        merged.year_range = None
    if current.year_range is not None:
        merged.year_range = deepcopy(current.year_range)
        merged.season = None
    if current.pre_race_features:
        merged.pre_race_features.update(current.pre_race_features)
    return merged


def check_required_slots(
    intent: Optional[Union[Intent, str]],
    entities: Union[ExtractedEntities, dict[str, Any]],
) -> Optional[str]:
    """
    Verify that required entity slots for `intent` are populated.

    Returns:
        A user-facing clarification prompt string if a required slot is missing,
        or None if the entities are sufficient for retrieval/prediction.
    """
    resolved_intent = _coerce_intent(intent)
    ent = _coerce_entities(entities) or ExtractedEntities()

    if resolved_intent is None or resolved_intent == Intent.OUT_OF_SCOPE:
        return None

    has_driver = len(ent.drivers) >= 1
    has_two_drivers = len(ent.drivers) >= 2
    has_constructor = len(ent.constructors) >= 1
    has_circuit = len(ent.circuits) >= 1
    has_race = ent.race is not None
    has_time = ent.season is not None or ent.year_range is not None

    if resolved_intent == Intent.DRIVER_PERFORMANCE:
        if not has_driver:
            return "Which driver would you like performance stats for?"

    elif resolved_intent == Intent.CONSTRUCTOR_PERFORMANCE:
        if not has_constructor:
            return "Which constructor (team) would you like performance or reliability stats for?"

    elif resolved_intent == Intent.HEAD_TO_HEAD:
        if not has_two_drivers:
            return "Please name two drivers you want to compare head-to-head."

    elif resolved_intent == Intent.RACE_AND_CIRCUIT_FACTS:
        if not (has_race or has_circuit):
            return "Which Grand Prix (with year) or circuit would you like facts about?"

    elif resolved_intent == Intent.QUALIFYING_AND_GRID:
        if not (has_driver or has_constructor or has_circuit or has_race or has_time):
            return "Which driver, circuit, Grand Prix, or season would you like qualifying/grid stats for?"

    elif resolved_intent == Intent.PIT_STOPS_AND_STRATEGY:
        if not (has_race or has_circuit or has_driver or has_constructor or has_time):
            return "Which Grand Prix, driver, or season would you like pit stop stats for?"

    elif resolved_intent == Intent.SEASON_AND_HISTORY:
        if not has_time:
            return "Which season or range of seasons are you asking about?"

    elif resolved_intent == Intent.RETIREMENTS_AND_DNFS:
        if not (has_driver or has_constructor or has_race or has_circuit or has_time):
            return "Which driver, constructor, race, or season would you like retirement/DNF stats for?"

    elif resolved_intent == Intent.PODIUM_PREDICTION:
        if not has_driver:
            return "Which driver would you like to predict a podium finish for?"

    return None


def run_preprocessing(
    user_message: str,
    cached_intent: Optional[Union[Intent, str]] = None,
    cached_entities: Optional[Union[ExtractedEntities, dict[str, Any]]] = None,
    classifier: Literal["neural", "rule"] = DEFAULT_CLASSIFIER,
) -> PreprocessResult:
    """
    Single preprocessing entry point called by Member 4 (app/backend.py).

    Returns a PreprocessResult containing ONLY the entities extracted from
    `user_message` (leaving session cache merging to Member 4's session_cache.py).
    """
    cleaned = user_message.strip()
    prev_intent = _coerce_intent(cached_intent)
    prev_entities = _coerce_entities(cached_entities)
    allow_followup = prev_intent is not None

    # 1. Always run entity extraction first (even on short follow-ups)
    extractor = _get_extractor()
    extraction: ExtractionOutput = extractor.extract(cleaned)
    entities = extraction.entities

    # 2. Run the deployed intent classifier
    intent: Optional[Intent] = None
    confidence: Optional[float] = None
    needs_rephrase = False
    rephrase_msg: Optional[str] = None

    if classifier == "rule":
        intent, confidence = _get_rule_classifier().classify(
            cleaned, allow_followup=allow_followup
        )
    else:
        neural_res = _get_neural_classifier().classify(
            cleaned, allow_followup=allow_followup
        )
        intent = neural_res.intent
        confidence = neural_res.confidence
        needs_rephrase = neural_res.needs_rephrase
        rephrase_msg = neural_res.clarification_msg

        # Rescue terse slot-only follow-ups (e.g., "Norris?", "Ferrari?") when a cache exists
        if (
            allow_followup
            and needs_rephrase
            and len(cleaned.split()) <= 4
            and (_has_any_entity(entities) or extraction.needs_clarification)
        ):
            intent = None
            confidence = None
            needs_rephrase = False
            rephrase_msg = None

    # 3. Out-of-scope: return immediately (Member 4 leaves session cache untouched)
    if intent == Intent.OUT_OF_SCOPE:
        entities.pre_race_features = {}
        return PreprocessResult(
            raw_message=user_message,
            intent=Intent.OUT_OF_SCOPE,
            confidence=confidence,
            entities=entities,
            is_followup=False,
            needs_clarification=False,
        )

    # 4. Rephrase required (low cosine similarity or small top-2 margin)
    if needs_rephrase:
        entities.pre_race_features = {}
        return PreprocessResult(
            raw_message=user_message,
            intent=None,
            confidence=confidence,
            entities=entities,
            is_followup=False,
            needs_clarification=True,
            clarification_type="rephrase",
            clarification_msg=rephrase_msg,
        )

    # 5. Determine follow-up flag and effective intent for downstream checks
    is_followup = intent is None and prev_intent is not None
    effective_intent = intent if intent is not None else prev_intent

    # Keep pre_race_features populated only for podium_prediction
    if effective_intent != Intent.PODIUM_PREDICTION:
        entities.pre_race_features = {}

    # 6. Ambiguous entity check (e.g., "Schumacher")
    if extraction.needs_clarification:
        return PreprocessResult(
            raw_message=user_message,
            intent=intent,
            confidence=confidence,
            entities=entities,
            is_followup=is_followup,
            needs_clarification=True,
            clarification_type="ambiguous_entity",
            clarification_msg=extraction.clarification_msg,
            ambiguous_options=extraction.ambiguous_options,
        )

    # 7. Required-slot check against effective entities (preview-merged on follow-ups/pronouns)
    uses_cached_context = is_followup or (
        prev_entities is not None and bool(_PRONOUN_RE.search(cleaned))
    )
    entities_for_slot_check = (
        _preview_merged_entities(prev_entities, entities)
        if uses_cached_context
        else entities
    )
    missing_msg = check_required_slots(effective_intent, entities_for_slot_check)
    if missing_msg is not None:
        return PreprocessResult(
            raw_message=user_message,
            intent=intent,
            confidence=confidence,
            entities=entities,
            is_followup=is_followup,
            needs_clarification=True,
            clarification_type="missing_entity",
            clarification_msg=missing_msg,
        )

    # 8. Clean, ready-to-route result (contains THIS message's entities only)
    return PreprocessResult(
        raw_message=user_message,
        intent=intent,
        confidence=confidence,
        entities=entities,
        is_followup=is_followup,
        needs_clarification=False,
    )


class PreprocessingPipeline:
    """Thin backward-compatible wrapper around run_preprocessing."""

    def __init__(
        self,
        extractor: Optional[EntityExtractor] = None,
        classifier: Literal["neural", "rule"] = DEFAULT_CLASSIFIER,
    ) -> None:
        global _EXTRACTOR
        if extractor is not None:
            _EXTRACTOR = extractor
        self.extractor = _get_extractor()
        self.classifier = classifier

    def process(
        self,
        text: str,
        cached_intent: Optional[Union[Intent, str]] = None,
        cached_entities: Optional[Union[ExtractedEntities, dict[str, Any]]] = None,
    ) -> PreprocessResult:
        return run_preprocessing(
            user_message=text,
            cached_intent=cached_intent,
            cached_entities=cached_entities,
            classifier=self.classifier,
        )


if __name__ == "__main__":
    r1 = run_preprocessing("How many wins did Hamilton have at Silverstone before 2020?")
    print("Turn 1:", r1.to_dict(), "\n")

    r2 = run_preprocessing(
        "And in 2020?",
        cached_intent=r1.intent,
        cached_entities=r1.entities,
    )
    print("Turn 2 (follow-up):", r2.to_dict(), "\n")

    r3 = run_preprocessing("How many wins did Schumacher have?")
    print("Turn 3 (ambiguous):", r3.to_dict(), "\n")

    r4 = run_preprocessing("How many podiums did he get in 2022?")
    print("Turn 4 (missing entity):", r4.to_dict(), "\n")

    r5 = run_preprocessing("Predict Norris starting P3 at the 2024 Miami Grand Prix")
    print("Turn 5 (prediction):", r5.to_dict(), "\n")