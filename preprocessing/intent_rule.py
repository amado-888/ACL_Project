# Rule-based + paraphrase pattern classifier
import re
from typing import Optional

from shared.intents import Intent


# Explicit follow-up patterns (short slot-swapping turns with no new intent)
FOLLOWUP_PATTERNS: list[str] = [
    r"^\s*(?:and|what about|how about|now)\b",
    r"^\s*(?:in\s+)?(?:19[5-9]\d|20[0-2]\d)\s*\??\s*$",
    r"^\s*(?:before|after|since)\s+(?:19[5-9]\d|20[0-2]\d)\s*\??\s*$",
    r"^\s*(?:between|from)\s+(?:19[5-9]\d|20[0-2]\d)\s*(?:and|to|-)\s*(?:19[5-9]\d|20[0-2]\d)\s*\??\s*$",
]

# Common constructor names used to distinguish constructor vs. driver performance queries
_CONSTRUCTOR_NAMES = (
    r"\b(?:ferrari|mercedes|red\s*bull|redbull|mclaren|williams|alpine|renault|"
    r"aston\s*martin|aston|haas|alfa\s*romeo|sauber|alphatauri|toro\s*rosso|"
    r"racing\s*point|force\s*india|lotus|jordan|benetton|tyrrell|brabham|"
    r"minardi|brawn|prost|stewart|bar|honda|toyota|bmw\s*sauber|manor|caterham)\b"
)

# Explicit out-of-scope patterns (non-F1 or F1 facts absent from the Ergast KG)
OUT_OF_SCOPE_PATTERNS: list[str] = [
    r"\b(?:salary|salaries|net\s+worth|contract|paid|earnings|money|wage)\b",
    r"\b(?:weather|rain\s+forecast|temperature|humidity)\b",
    r"\b(?:tyre|tire)\s*(?:compound|degradation|wear|choice|soft|medium|hard)\b",
    r"\b(?:team\s+radio|radio\s+message|transcript|interview|quote)\b",
    r"\b(?:wife|girlfriend|partner|married|instagram|twitter|net\s+worth|height|weight)\b",
    r"\b(?:ticket|tickets|broadcast|tv\s+channel|watch\s+live|stream)\b",
    r"\b(?:football|soccer|basketball|nba|premier\s+league|recipe|cook|stock\s+market|bitcoin|president|capital\s+of)\b",
    r"\b(?:next\s+race|upcoming\s+race|tomorrow|live\s+timing|current\s+weather)\b",
]

# Weighted regex rules per intent: list of (pattern, weight)
INTENT_RULES: dict[Intent, list[tuple[str, int]]] = {
    Intent.PODIUM_PREDICTION: [
        (r"\b(?:predict|prediction|forecast|estimate|probability|likelihood|odds)\b", 4),
        (r"\b(?:will|would|could|can)\b.*\b(?:podium|top\s*3|finish\s+on\s+the\s+podium)\b", 4),
        (r"\b(?:podium\s+chance|chances\s+of\s+(?:a\s+)?podium|likely\s+to\s+(?:make|get|finish\s+on)\s+(?:the\s+)?podium)\b", 4),
        (r"\b(?:what\s+if|suppose|assuming)\b.*\b(?:starts?|starting|grid|qualif|p\d{1,2})\b", 4),
        (r"\b(?:starting\s+p\d{1,2}|from\s+p\d{1,2})\b.*\b(?:podium|predict|chance)\b", 3),
    ],
    Intent.HEAD_TO_HEAD: [
        (r"\b(?:head\s*to\s*head|h2h)\b", 4),
        (r"(?<!grid\s)\b(?:vs\.?|versus)\b", 4),
        (r"\bwho\s+(?:was\s+better|did\s+better|won\s+more|scored\s+more|finished\s+higher)\b.*\bor\b", 4),
        (r"\b(?:finished\s+ahead|beat|outperformed|outscored|better\s+than|ahead\s+of)\b", 3),
        (r"\b(?:compare|comparison|compared\s+to|against\s+each\s+other)\b", 3),
        (r"\b(?:teammate|teammates|shared\s+races|same\s+team)\b", 3),
    ],
    Intent.PIT_STOPS_AND_STRATEGY: [
        (r"\b(?:pit\s*stops?|pitstops?|pit\s+lane|pit\s+strategy|pit\s+crew)\b", 4),
        (r"\b(?:fastest\s+stop|quickest\s+stop|shortest\s+stop|slowest\s+stop)\b", 4),
        (r"\b(?:average\s+stops|how\s+many\s+stops|number\s+of\s+stops|stops\s+per\s+(?:race|driver))\b", 4),
        (r"\b(?:pit\s+duration|time\s+in\s+the\s+pits|pitted|boxing|boxed)\b", 3),
    ],
    Intent.RETIREMENTS_AND_DNFS: [
        (r"\b(?:dnfs?|did\s+not\s+finish|failed\s+to\s+finish)\b", 4),
        (r"\b(?:retire|retired|retirements?|retiring)\b", 4),
        (r"\b(?:crash|crashed|crashes|collision|collisions|accident|accidents)\b", 3),
        (r"\b(?:(?:mechanical|engine|gearbox|brakes?)\s+failures?|hydraulics?|suspension)\b", 3),
        (r"\b(?:disqualified|dsq|spun\s+off|not\s+classified|reasons?\s+for\s+retiring)\b", 3),
    ],
    Intent.QUALIFYING_AND_GRID: [
        (r"\b(?:qualifying|qualified|quali|q1|q2|q3)\b", 4),
        (r"\b(?:pole\s+positions?|poles|on\s+pole|from\s+pole|front\s+row)\b", 4),
        (r"\b(?:gained\s+the\s+most\s+places|most\s+positions\s+gained|places\s+gained|positions\s+gained|grid\s+vs\.?\s*finish)\b", 4),
        (r"\b(?:grid\s+position|starting\s+grid|starting\s+position|from\s+the\s+grid)\b", 3),
        (r"\b(?:outqualified|lap\s+time\s+in\s+quali)\b", 3),
    ],
    Intent.SEASON_AND_HISTORY: [
        (r"\b(?:changed\s+teams?|switched\s+teams?|moved\s+teams?|team\s+changes?|transfers?)\b", 4),
        (r"\b(?:championship|championships|world\s+champion|title|titles|wdc|wcc)\b", 4),
        (r"\b(?:points\s+leader|season\s+standings|final\s+standings|who\s+won\s+the\s+\d{4}\s+season)\b", 4),
        (r"\b(?:which\s+drivers?\s+(?:raced|competed|drove)\s+in|drivers?\s+per\s+season|roster|lineup)\b", 3),
        (r"\b(?:between\s+\d{4}\s+and\s+\d{4})\b.*\b(?:teams?|drivers?|switched|moved)\b", 3),
    ],
    Intent.RACE_AND_CIRCUIT_FACTS: [
        (r"\b(?:who\s+won\s+the\s+(?:19[5-9]\d|20[0-2]\d)(?!\s*(?:season|championship|title|wdc|wcc))|winner\s+of\s+the|race\s+winner)\b", 4),
        (r"\b(?:podium\s+(?:of|at|for)\s+the\s+(?:19[5-9]\d|20[0-2]\d)|top\s+3\s+(?:at|in)\s+the)\b", 4),
        (r"\b(?:where\s+is|located|location\s+of|which\s+country|what\s+city)\b", 4),
        (r"\b(?:races?\s+held\s+at|how\s+many\s+(?:races|grand\s+prix)\s+(?:were\s+held|took\s+place|have\s+been\s+held))\b", 4),
        (r"\b(?:circuit\s+facts|track\s+location|altitude|coordinates|fastest\s+lap\s+(?:at|in)\s+the)\b", 3),
        (r"\b(?:grand\s+prix|gp)\b.*\b(?:winner|won|results?|podium)\b", 3),
    ],
    Intent.CONSTRUCTOR_PERFORMANCE: [
        (r"\b(?:reliable|reliability|finish\s+rate|completion\s+rate)\b", 4),
        (
            rf"\b(?:points|wins|podiums|victories|races)\s+did\s+{_CONSTRUCTOR_NAMES}"
            rf"|{_CONSTRUCTOR_NAMES}(?:'s)?\s+(?:points|wins|podiums|victories|score|scored|average\s+finish)\b",
            4,
        ),
        (r"\b(?:constructor|constructors|team\s+performance|team\s+points|team\s+wins)\b", 3),
        (_CONSTRUCTOR_NAMES, 2),
        (r"\b(?:points|wins|victories|podiums|1-2\s+finishes|average\s+finish)\b", 1),
    ],
    Intent.DRIVER_PERFORMANCE: [
        (r"\b(?:career\s+(?:wins|podiums|points|starts|races)|all[\s-]time)\b", 3),
        (r"\b(?:how\s+many\s+(?:wins|podiums|points|victories|races|starts)|(?:podiums?|wins?|points?)\s+did)\b", 2),
        (r"\b(?:average\s+finish|best\s+finish|season\s+points|total\s+points|total\s+wins)\b", 2),
        (r"\b(?:did\s+\w+\s+(?:score|win|get|finish|have))\b", 2),
        (r"\b(?:performance|stats|statistics|record\s+at)\b", 2),
    ],
}

# Tie-break order when two intents achieve the exact same top score (most specific first)
TIE_BREAK_PRIORITY: list[Intent] = [
    Intent.PODIUM_PREDICTION,
    Intent.HEAD_TO_HEAD,
    Intent.PIT_STOPS_AND_STRATEGY,
    Intent.RETIREMENTS_AND_DNFS,
    Intent.QUALIFYING_AND_GRID,
    Intent.SEASON_AND_HISTORY,
    Intent.RACE_AND_CIRCUIT_FACTS,
    Intent.CONSTRUCTOR_PERFORMANCE,
    Intent.DRIVER_PERFORMANCE,
]


class RuleIntentClassifier:
    """Deterministic keyword, regex, and paraphrase-pattern intent classifier."""

    def __init__(self) -> None:
        self._compiled_oos = [re.compile(p, re.IGNORECASE) for p in OUT_OF_SCOPE_PATTERNS]
        self._compiled_followups = [re.compile(p, re.IGNORECASE) for p in FOLLOWUP_PATTERNS]
        self._compiled_rules: dict[Intent, list[tuple[re.Pattern[str], int]]] = {
            intent: [(re.compile(pattern, re.IGNORECASE), weight) for pattern, weight in rules]
            for intent, rules in INTENT_RULES.items()
        }

    def _is_followup_phrase(self, text: str) -> bool:
        return any(p.search(text) for p in self._compiled_followups)

    def score_intents(self, text: str) -> dict[Intent, int]:
        """Return raw rule scores for each in-domain intent (useful for debugging)."""
        scores: dict[Intent, int] = {}
        for intent, patterns in self._compiled_rules.items():
            scores[intent] = sum(weight for pat, weight in patterns if pat.search(text))
        return scores

    def classify(
        self, text: str, allow_followup: bool = False
    ) -> tuple[Optional[Intent], Optional[float]]:
        """
        Classify a user message into one of the 10 Intents.

        Returns:
            (intent, confidence) where confidence is None for rule-based classification
            (matching PreprocessResult schema). Returns (None, None) only when
            allow_followup=True and the message is a short follow-up with no new intent.
        """
        cleaned = text.strip()
        if not cleaned:
            return Intent.OUT_OF_SCOPE, None

        # 1. Explicit out-of-scope check first
        if any(p.search(cleaned) for p in self._compiled_oos):
            return Intent.OUT_OF_SCOPE, None

        # 2. Score all 9 in-domain intents
        scores = self.score_intents(cleaned)
        best_score = max(scores.values(), default=0)

        # 3. No intent matched -> either a short follow-up or out-of-scope
        if best_score == 0:
            if allow_followup and self._is_followup_phrase(cleaned):
                return None, None
            return Intent.OUT_OF_SCOPE, None

        # 4. Pick highest-scoring intent using deterministic tie-break priority
        for intent in TIE_BREAK_PRIORITY:
            if scores.get(intent, 0) == best_score:
                return intent, None

        return Intent.OUT_OF_SCOPE, None


if __name__ == "__main__":
    clf = RuleIntentClassifier()
    samples = [
        ("How many podiums did Leclerc get in 2022?", False),
        ("How reliable was Williams between 2014 and 2021?", False),
        ("How many points did Ferrari score in 2023?", False),
        ("Who finished ahead more often, Norris or Ricciardo at McLaren?", False),
        ("Who won the 2019 German Grand Prix?", False),
        ("Which driver gained the most places from the grid at Monza in 2021?", False),
        ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", False),
        ("Which drivers changed teams between 2020 and 2021?", False),
        ("How many DNFs did Verstappen have from mechanical failures?", False),
        ("Predict Norris starting P3 at the 2024 Miami Grand Prix", False),
        ("What is Lewis Hamilton's salary at Ferrari?", False),
        ("Who won the Champions League last year?", False),
        ("And in 2020?", True),
        ("What about Norris?", True),
    ]

    for query, followup in samples:
        intent, conf = clf.classify(query, allow_followup=followup)
        print(f"Q: {query}\n  -> {intent} (followup={followup})\n")