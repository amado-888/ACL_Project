from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional
from shared.intents import Intent


# =====================================================================
# 1. Member 1 (Preprocessing) -> Member 4 (Cache/UI) & Member 2 (Retrieval)
# =====================================================================

@dataclass
class YearRange:
    start: Optional[int] = None
    end: Optional[int] = None


@dataclass
class ExtractedEntities:
    drivers: list[dict[str, Any]] = field(default_factory=list)       # [{"driverId": 1, "name": "Lewis Hamilton"}]
    constructors: list[dict[str, Any]] = field(default_factory=list)  # [{"constructorId": 131, "name": "Mercedes"}]
    circuits: list[dict[str, Any]] = field(default_factory=list)      # [{"circuitId": 9, "name": "Silverstone Circuit"}]
    race: Optional[dict[str, Any]] = None                             # {"raceId": 1126, "name": "Miami Grand Prix", "year": 2024}
    season: Optional[int] = None                                      # e.g., 2021
    year_range: Optional[YearRange] = None                            # e.g., YearRange(start=2014, end=2021)
    pre_race_features: dict[str, Any] = field(default_factory=dict)   # Populated only for podium_prediction

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreprocessResult:
    raw_message: str
    intent: Optional[Intent] = None
    confidence: Optional[float] = None
    entities: ExtractedEntities = field(default_factory=ExtractedEntities)
    is_followup: bool = False
    needs_clarification: bool = False
    clarification_type: Optional[Literal["rephrase", "missing_entity", "ambiguous_entity"]] = None
    clarification_msg: Optional[str] = None
    ambiguous_options: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["intent"] = self.intent.value if self.intent else None
        return data


# =====================================================================
# 2. Member 2 (Retrieval & Prediction) -> Member 3 (LLM) & Member 4 (UI)
# =====================================================================

@dataclass
class GraphData:
    nodes: list[dict[str, Any]] = field(default_factory=list)         # [{"id": "d_1", "label": "Driver", "name": "Lewis Hamilton"}]
    edges: list[dict[str, Any]] = field(default_factory=list)         # [{"source": "res_1", "target": "d_1", "type": "BY_DRIVER"}]
    statements: list[str] = field(default_factory=list)               # ["(Result:1)-[:BY_DRIVER]->(Driver:Lewis Hamilton)"]


@dataclass
class RetrievalResult:
    intent: Intent
    template_name: str
    cypher: str
    params: dict[str, Any] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    is_empty: bool = False
    is_graph: bool = False
    scope_note: str = "Grand Prix results only (excludes sprint races)."
    graph_data: Optional[GraphData] = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["intent"] = self.intent.value
        return data


@dataclass
class FeatureSpec:
    name: str
    label: str
    dtype: Literal["int", "float", "category"]
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    default: Any = None
    unit: str = ""
    help_text: str = ""
    options: list[Any] = field(default_factory=list)                  # Used only when dtype == "category"


@dataclass
class FeatureContribution:
    feature: str
    value: Any
    contribution: float


@dataclass
class PredictionBundle:
    driver: str
    race: str
    feature_values: dict[str, Any]
    probability: float
    threshold: float
    predicted_class: Literal["Podium", "Not Podium"]
    defaulted_fields: list[str] = field(default_factory=list)         # Rendered in gray in Prediction View
    actual_finish: Optional[int] = None                               # positionOrder if historical race is known
    positive_contributions: list[FeatureContribution] = field(default_factory=list)
    negative_contributions: list[FeatureContribution] = field(default_factory=list)
    global_shap_findings: list[str] = field(default_factory=list)
    pre_race_kg_facts: list[str] = field(default_factory=list)
    explanation_plot: Any = None                                      # Matplotlib Figure (typed as Any to avoid hard dependency)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["explanation_plot"] = None                               # Figures are not JSON-serializable
        return data


# =====================================================================
# 3. Member 3 (LLM Layer) -> Member 4 (UI & Logging)
# =====================================================================

@dataclass
class ModelResponse:
    model_id: str
    answer: str
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: Optional[str] = None                                       # None or exact string "API connection error"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DualModelResponse:
    prompt: str
    prompt_mode: Literal["zero_shot", "few_shot"] = "few_shot"
    responses: list[ModelResponse] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExplanationResponse:
    model_id: str
    prompt: str
    explanation: str
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: Optional[str] = None                                       # None or exact string "API connection error"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =====================================================================
# 4. Member 4 (Session State & Cache)
# =====================================================================

@dataclass
class SessionCacheState:
    session_id: str
    turn_id: int = 0
    active_view: Literal["chat", "prediction"] = "chat"
    last_intent: Optional[Intent] = None
    entities: ExtractedEntities = field(default_factory=ExtractedEntities)
    pending_clarification: Optional[PreprocessResult] = None
    prefill_prediction: Optional[ExtractedEntities] = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["last_intent"] = self.last_intent.value if self.last_intent else None
        return data