# Embedding similarity or LLM intent classifier
from dataclasses import dataclass, field
import re
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from preprocessing.intent_rule import FOLLOWUP_PATTERNS, OUT_OF_SCOPE_PATTERNS
from shared.intents import Intent


# Representative example phrasings per intent (kept distinct from the 50+ eval test set)
INTENT_EXAMPLES: dict[Intent, list[str]] = {
    Intent.DRIVER_PERFORMANCE: [
        "What is the number of Grand Prix victories a driver took in one year?",
        "How many times did a driver end a season in the top three?",
        "What is the lifetime points total of a driver?",
        "How many races has a driver entered since debuting in Formula 1?",
        "Where does a driver typically end up at a particular track?",
        "How many times did a driver win at a given circuit?",
        "What was a driver's overall score in the championship for a given year?",
        "Give me a statistical summary of a driver's season.",
        "How many Grands Prix did Michael Schumacher win in 2002?",
        "What was Lando Norris's total points haul in 2022?",
        "Where does Nico Hulkenberg usually finish at Monza?",
    ],
    Intent.CONSTRUCTOR_PERFORMANCE: [
        "What was a team's total score in the constructors' standings for a year?",
        "How dependable were a team's cars over several consecutive seasons?",
        "In what share of entries did a constructor see the chequered flag?",
        "Where did a team's cars typically end up in the results over a season?",
        "How many Grands Prix did a manufacturer win in a given year?",
        "How many times did both cars of a team take the top two places?",
        "How did a team perform overall in a particular championship?",
        "How frequently did a team's cars last the full race distance?",
        "How many points did Williams score in 2014?",
        "How many Grands Prix did Williams win in 1996?",
        "What share of races did Renault cars complete between 2010 and 2013?",
    ],
    Intent.HEAD_TO_HEAD: [
        "Which of two teammates beat the other more often on Sundays?",
        "Between two drivers sharing a garage, who scored the higher points total?",
        "Who got the better of their team partner over the year?",
        "Put two drivers from the same squad side by side and compare their results.",
        "In races where both teammates took the start, who was placed higher more times?",
        "Who was the stronger driver, one or their teammate, in a given campaign?",
        "How did a driver's record stack up against the other car in their team?",
        "Which team partner had the better record in their time together?",
        "Did Michael Schumacher beat Rubens Barrichello more often at Ferrari?",
        "Lando Norris vs Daniel Ricciardo at McLaren in 2021: who came out ahead?",
        "How did Mark Webber's results compare with his Red Bull teammate's in 2011?",
    ],
    Intent.RACE_AND_CIRCUIT_FACTS: [
        "Which driver was victorious at a given Grand Prix?",
        "Who were the top three finishers of a particular race?",
        "In what nation is this track found?",
        "In which town or city does this circuit sit?",
        "How many editions of the Grand Prix has this venue staged?",
        "Which country does this racing venue belong to?",
        "Who took the win in a specific year's race at this track?",
        "How many Formula 1 events have taken place at this venue overall?",
        "Who won the 2019 Hungarian Grand Prix?",
        "Who finished in the top three at the 2017 Singapore Grand Prix?",
        "Which country is the Hungaroring in, and how many Grands Prix has it hosted?",
    ],
    Intent.QUALIFYING_AND_GRID: [
        "What is the career count of a driver's fastest-in-qualifying results?",
        "Which driver made up the most places between the start and the finish?",
        "How often did a driver advance to the last qualifying segment?",
        "How did a driver's starting slot compare with where they ended up?",
        "Which two drivers lined up at the front of the grid for a race?",
        "Where did a driver usually line up on the grid over a year?",
        "Who gained the largest number of spots during a race after starting deep in the field?",
        "How many times did a driver get through to the top-ten shootout?",
        "How many times did Nigel Mansell start from the front of the grid?",
        "Who made up the most places at the 2019 Brazilian Grand Prix?",
        "What was Lando Norris's typical qualifying position in 2022?",
    ],
    Intent.PIT_STOPS_AND_STRATEGY: [
        "Which crew completed the fastest tyre change in a race?",
        "How many visits to the pit lane did the typical driver make in a race?",
        "How many separate stops did a driver make on race day?",
        "What was the lowest stationary time recorded in the pits at an event?",
        "Which Grand Prix in a given year featured the most pit lane visits overall?",
        "Which team had the swiftest service time in a race?",
        "How many stops were made altogether by the field at a race?",
        "How did the pit-stop plans of different drivers differ in a race?",
        "Which team had the fastest pit stop at the 2019 German Grand Prix?",
        "How many times did Lance Stroll pit at the 2022 Australian Grand Prix?",
        "How many stops did the average driver make at the 2022 Spanish Grand Prix?",
    ],
    Intent.SEASON_AND_HISTORY: [
        "Which drivers left one team for another going into a new year?",
        "Who finished first in the drivers' standings after the last race of a year?",
        "Which team won the teams' title at the end of a given year?",
        "Who was on the entry list for a particular championship?",
        "Which racers changed employers between two consecutive years?",
        "Who became world champion in a given year?",
        "What were the final standings at the end of a season?",
        "Which drivers were part of the grid in a given year?",
        "Which drivers moved to a new team between 2020 and 2021?",
        "Who won the drivers' world championship in 1999?",
        "Which constructor took the teams' title in 2014, and who was on the entry list in 2005?",
    ],
    Intent.RETIREMENTS_AND_DNFS: [
        "How often did a driver's race end early in a given year?",
        "How many races did a driver not see the end of in a season?",
        "What were the leading reasons cars stopped running during a year?",
        "How many power unit or gearbox breakdowns did a team suffer?",
        "Which drivers ran into each other or went off the track in a race?",
        "How many times was a driver excluded from results or left unclassified?",
        "What types of problems forced cars out of races in a given season?",
        "How many times did a driver abandon a race through a technical problem?",
        "How many times did Pierre Gasly retire from a race in 2019?",
        "How many gearbox failures did Haas suffer in 2018?",
        "Which drivers collided at the 2019 Austrian Grand Prix?",
    ],
    Intent.PODIUM_PREDICTION: [
        "Is a driver likely to end up among the top three at an upcoming race?",
        "If a driver lines up Nth on the grid, what is the likelihood of a top-three result?",
        "Give me a probability that a driver climbs onto the rostrum from a given starting slot.",
        "How good is the chance that a front-row starter finishes in the top three?",
        "Based on grid position, how likely is a driver to take a trophy at the next race?",
        "Assuming a driver starts mid-grid, could they still reach the podium?",
        "Project whether a driver will make the top three at a given Grand Prix.",
        "What is the likelihood of a driver finishing in the top three after qualifying in a given slot?",
        "How likely is Lando Norris to get a trophy at Miami 2024 if he starts third?",
        "Could Carlos Sainz reach the top three in Spain 2024 after qualifying fifth?",
        "What is the probability of Fernando Alonso finishing on the podium from eighth on the grid at Bahrain 2024?",
    ],
    Intent.OUT_OF_SCOPE: [
        "What is a driver's net worth or yearly earnings?",
        "Is a thunderstorm expected at the circuit this weekend?",
        "Which rubber compound degraded the fastest over a stint?",
        "What did a race engineer tell the driver over the radio?",
        "Who won the Super Bowl, the Wimbledon final, or the Premier League?",
        "Suggest a good recipe for dinner or give me tips for investing in crypto.",
        "Which channel or app broadcasts the Grand Prix live?",
        "How much do tickets to the race cost, and where are the best grandstand seats?",
        "How much does Lewis Hamilton earn from his Mercedes deal?",
        "Will it snow at Spa during the 2025 race weekend?",
        "Who won the 2018 Wimbledon men's final?",
    ],
}

@dataclass
class NeuralIntentResult:
    intent: Optional[Intent]
    confidence: Optional[float]
    needs_rephrase: bool = False
    clarification_msg: Optional[str] = None
    top_scores: list[tuple[Intent, float]] = field(default_factory=list)


class NeuralIntentClassifier:
    """
    Embedding-similarity intent classifier using cosine similarity with
    minimum-score and top-2 margin thresholds.
    M1: all-MiniLM-L6-v2
    M2: BAAI/bge-small-en-v1.5
    M3: Qwen/Qwen3-Embedding-0.6B
    """

    def __init__(
        self,
        model_name: str ="Qwen/Qwen3-Embedding-0.6B",
        min_score: float = 0.5,
        min_margin: float = 0.025,
    ) -> None:
        self.model_name = model_name
        self.min_score = min_score
        self.min_margin = min_margin

        self._model = SentenceTransformer(model_name)
        self._compiled_oos = [re.compile(p, re.IGNORECASE) for p in OUT_OF_SCOPE_PATTERNS]
        self._compiled_followups = [re.compile(p, re.IGNORECASE) for p in FOLLOWUP_PATTERNS]

        # Pre-compute L2-normalized exemplar embeddings once at initialization
        self._intent_embeddings: dict[Intent, np.ndarray] = {}
        for intent, examples in INTENT_EXAMPLES.items():
            vecs = self._model.encode(
                examples,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            self._intent_embeddings[intent] = vecs

    def _is_followup_phrase(self, text: str) -> bool:
        return any(p.search(text) for p in self._compiled_followups)

    def _is_explicit_oos(self, text: str) -> bool:
        return any(p.search(text) for p in self._compiled_oos)

    def score_intents(self, text: str) -> list[tuple[Intent, float]]:
        """Return all intents sorted descending by max cosine similarity."""
        query_vec = self._model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        scores: list[tuple[Intent, float]] = []
        for intent, exemplar_matrix in self._intent_embeddings.items():
            # Both vectors are L2-normalized, so dot product == cosine similarity
            sims = exemplar_matrix @ query_vec
            scores.append((intent, float(np.max(sims))))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores

    def classify(
        self, text: str, allow_followup: bool = False
    ) -> NeuralIntentResult:
        """
        Classify a user message using embedding cosine similarity.

        - Returns intent=None (no rephrase) for short follow-ups when allow_followup=True.
        - Never marks a message OUT_OF_SCOPE due to low similarity alone; low score
          or small top-2 margin triggers needs_rephrase=True.
        """
        cleaned = text.strip()
        if not cleaned:
            return NeuralIntentResult(
                intent=None,
                confidence=0.0,
                needs_rephrase=True,
                clarification_msg="Please enter a Formula 1 question so I can help.",
            )

        # 1. Explicit out-of-scope pattern check (non-KG F1 topics & non-F1 domains)
        if self._is_explicit_oos(cleaned):
            return NeuralIntentResult(
                intent=Intent.OUT_OF_SCOPE,
                confidence=1.0,
                needs_rephrase=False,
            )

        # 2. Short slot-only follow-up check (preserves cached intent in pipeline)
        if allow_followup and self._is_followup_phrase(cleaned):
            return NeuralIntentResult(
                intent=None,
                confidence=None,
                needs_rephrase=False,
            )

        # 3. Cosine similarity against pre-computed exemplar embeddings
        ranked = self.score_intents(cleaned)
        best_intent, best_score = ranked[0]
        second_intent, second_score = ranked[1]
        margin = best_score - second_score

        # 4. Enforce minimum score and margin -> ask to rephrase instead of guessing
        if best_score < self.min_score:
            return NeuralIntentResult(
                intent=None,
                confidence=round(best_score, 4),
                needs_rephrase=True,
                clarification_msg=(
                    "I'm not fully sure what you're asking. Could you rephrase your "
                    "Formula 1 question with a bit more detail?"
                ),
                top_scores=ranked[:3],
            )

        if margin < self.min_margin:
            return NeuralIntentResult(
                intent=None,
                confidence=round(best_score, 4),
                needs_rephrase=True,
                clarification_msg=(
                    f"Your question could relate to either '{best_intent.value.replace('_', ' ')}' "
                    f"or '{second_intent.value.replace('_', ' ')}'. Could you rephrase to clarify?"
                ),
                top_scores=ranked[:3],
            )

        return NeuralIntentResult(
            intent=best_intent,
            confidence=round(best_score, 4),
            needs_rephrase=False,
            top_scores=ranked[:3],
        )


if __name__ == "__main__":
    clf = NeuralIntentClassifier()
    samples = [
        ("How many podiums did Leclerc get in 2022?", False),
        ("How reliable was Williams between 2014 and 2021?", False),
        ("Who finished ahead more often, Norris or Ricciardo at McLaren?", False),
        ("Who won the 2019 German Grand Prix?", False),
        ("Which driver gained the most places from the grid at Monza in 2021?", False),
        ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", False),
        ("Which drivers changed teams between 2020 and 2021?", False),
        ("How many DNFs did Verstappen have from mechanical failures?", False),
        ("Predict Norris starting P3 at the 2024 Miami Grand Prix", False),
        ("What is Lewis Hamilton's salary at Ferrari?", False),
        ("Tell me something interesting about F1", False),  # Should trigger rephrase, NOT OOS
        ("And in 2020?", True),
    ]

    for query, followup in samples:
        res = clf.classify(query, allow_followup=followup)
        print(f"Q: {query}")
        print(
            f"  -> intent={res.intent}, conf={res.confidence}, "
            f"rephrase={res.needs_rephrase}"
        )
        if res.top_scores:
            top3 = [(i.value, round(s, 3)) for i, s in res.top_scores]
            print(f"     top3={top3}")
        print()