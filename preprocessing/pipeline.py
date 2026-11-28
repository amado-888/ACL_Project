from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Optional

from preprocessing.entity_extractor import EntityExtractor, ExtractionOutput, _normalize
from shared.schemas import ExtractedEntities, Intent, PreprocessResult


@dataclass
class ConversationState:
    last_entities: Optional[ExtractedEntities] = None
    last_intent: Optional[Intent] = None
    pending_entities: Optional[ExtractedEntities] = None
    pending_intent: Optional[Intent] = None
    pending_confidence: Optional[float] = None
    pending_options: list[str] = field(default_factory=list)


class PreprocessingPipeline:
    def __init__(self, extractor: Optional[EntityExtractor] = None) -> None:
        self.extractor = extractor or EntityExtractor()
        self.state = ConversationState()

    def process(self, text: str) -> PreprocessResult:
        # 1. Check if the user is answering a previous clarification prompt
        if self.state.pending_options and self.state.pending_entities:
            resolved = self._resolve_clarification(text)
            if resolved is not None:
                entities = self.state.pending_entities
                entities.drivers.append(resolved)
                intent = self.state.pending_intent
                confidence = self.state.pending_confidence
                self._clear_pending()

                self.state.last_entities = deepcopy(entities)
                self.state.last_intent = intent
                return PreprocessResult(
                    raw_message=text,
                    intent=intent,
                    confidence=confidence,
                    entities=entities,
                    is_followup=True,
                    needs_clarification=False,
                )
            # User ignored the clarification and asked a new question
            self._clear_pending()

        # 2. Run deterministic entity extraction
        extraction: ExtractionOutput = self.extractor.extract(text)
        entities = extraction.entities

        # 3. Short-circuit if a surname was ambiguous
        if extraction.needs_clarification:
            self.state.pending_entities = deepcopy(entities)
            self.state.pending_options = extraction.ambiguous_options
            return PreprocessResult(
                raw_message=text,
                entities=entities,
                needs_clarification=True,
                clarification_type="ambiguous_entity",
                clarification_msg=extraction.clarification_msg,
                ambiguous_options=extraction.ambiguous_options,
            )

        # 4. Carry over primary entities on follow-up turns (e.g., "And in 2020?")
        entities, is_followup = self._apply_followup_carryover(entities)

        # 5. Update state and return (intent/confidence plug in right above this step)
        self.state.last_entities = deepcopy(entities)
        return PreprocessResult(
            raw_message=text,
            entities=entities,
            is_followup=is_followup,
            needs_clarification=False,
        )

    def _resolve_clarification(self, reply: str) -> Optional[dict[str, Any]]:
        reply_clean = _normalize(reply)
        if not reply_clean:
            return None

        matches = [
            opt for opt in self.state.pending_options
            if reply_clean in _normalize(opt)
        ]
        if len(matches) == 1:
            full_key = _normalize(matches[0])
            return self.extractor.driver_full_names.get(full_key)
        return None

    def _apply_followup_carryover(
        self, current: ExtractedEntities
    ) -> tuple[ExtractedEntities, bool]:
        prev = self.state.last_entities
        if prev is None:
            return current, False

        has_primary = bool(current.drivers or current.constructors or current.circuits)
        has_time_update = current.season is not None or current.year_range is not None

        if not has_primary and has_time_update:
            merged = deepcopy(prev)
            merged.season = current.season
            merged.year_range = current.year_range
            merged.race = current.race
            merged.pre_race_features = current.pre_race_features
            return merged, True

        return current, False

    def _clear_pending(self) -> None:
        self.state.pending_entities = None
        self.state.pending_intent = None
        self.state.pending_confidence = None
        self.state.pending_options = []


if __name__ == "__main__":
    pipe = PreprocessingPipeline()

    turns = [
        "How many wins did Schumacher have at Silverstone?",
        "Michael",
        "And in 2020?",
    ]
    for q in turns:
        res = pipe.process(q)
        print(f"User: {q}")
        print(f"  Result: {res.to_dict()}\n")