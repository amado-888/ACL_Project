# Alias/surname/city resolution + missing/ambiguous checks

import csv
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any
from dataclasses import dataclass, field
from typing import Any, Optional

from rapidfuzz import fuzz, process

from shared.config import PROJECT_ROOT
from shared.schemas import ExtractedEntities, YearRange

from shared.config import PROJECT_ROOT

# Common English / F1 words that happen to be obscure historical driver surnames
SURNAME_STOPWORDS: set[str] = {
    "best", "short", "long", "young", "white", "black", "brown", "green",
    "speed", "race", "cross", "bell", "read", "park", "wing", "bond",
    "day", "may", "rose", "wise", "wild", "smart", "sharp", "king",
    "hall", "ward", "wood", "lane", "hand", "head", "cook", "west",
    "east", "north", "south", "fast", "more", "most", "less", "last",
    "pole", "grid", "stop", "time", "year", "team", "wins", "loss", "aston"
}

# Uppercase 3-letter tokens that are NOT driver broadcast codes
CODE_STOPWORDS: set[str] = {"DNF", "DNS", "DSQ", "USA", "UAE", "GBR", "API", "LLM", "HOW", "WHO", "THE", "AND", "FOR"}

CONSTRUCTOR_PRIORITY: set[str] = {"mclaren", "williams"}

@dataclass
class ExtractionOutput:
    entities: ExtractedEntities = field(default_factory=ExtractedEntities)
    needs_clarification: bool = False
    clarification_msg: Optional[str] = None
    ambiguous_options: list[str] = field(default_factory=list)

def _normalize(text: str) -> str:
    """Strip accents, lowercase, remove punctuation, and collapse spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


# Common colloquial / compact constructor names -> canonical name in constructors.csv
CONSTRUCTOR_ALIASES: dict[str, str] = {
    "redbull": "Red Bull",
    "red bull racing": "Red Bull",
    "rbr": "Red Bull",
    "mercedes amg": "Mercedes",
    "merc": "Mercedes",
    "scuderia ferrari": "Ferrari",
    "aston": "Aston Martin",
    "haas": "Haas F1 Team",
    "alfa": "Alfa Romeo",
    "alphatauri": "AlphaTauri",
    "alpha tauri": "AlphaTauri",
    "toro rosso": "Toro Rosso",
    "vcarb": "RB F1 Team",
    "racing bulls": "RB F1 Team",
    "force india": "Force India",
    "racing point": "Racing Point",
    "alpine": "Alpine F1 Team",
}


class EntityExtractor:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else PROJECT_ROOT

        # Driver indexes
        self.driver_full_names: dict[str, dict[str, Any]] = {}
        self.driver_surnames: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.driver_codes: dict[str, list[dict[str, Any]]] = defaultdict(list)

        # Constructor, circuit, and race indexes
        self.constructors: dict[str, dict[str, Any]] = {}
        self.circuits: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.races: dict[tuple[str, int], dict[str, Any]] = {}

        self._load_drivers()
        self._load_constructors()
        self._load_circuits()
        self._load_races()
        # Pre-sort keys longest-first for greedy phrase matching
        self._sorted_driver_full_names = sorted(self.driver_full_names, key=len, reverse=True)
        self._sorted_constructor_keys = sorted(self.constructors, key=len, reverse=True)
        self._sorted_circuit_keys = sorted(self.circuits, key=len, reverse=True)

    def _load_drivers(self) -> None:
        with (self.data_dir / "drivers.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                full_name = f"{row['forename']} {row['surname']}".strip()
                entry = {"driverId": int(row["driverId"]), "name": full_name}

                self.driver_full_names[_normalize(full_name)] = entry
                self.driver_surnames[_normalize(row["surname"])].append(entry)

                code = row.get("code", "").strip()
                if code and code != r"\N":
                    self.driver_codes[code.upper()].append(entry)

    def _load_constructors(self) -> None:
        by_canonical_name: dict[str, dict[str, Any]] = {}
        with (self.data_dir / "constructors.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                entry = {
                    "constructorId": int(row["constructorId"]),
                    "name": row["name"],
                }
                by_canonical_name[row["name"]] = entry
                self.constructors[_normalize(row["name"])] = entry
                self.constructors[_normalize(row["constructorRef"])] = entry

        # Attach manual aliases to their matching CSV records
        for alias, canonical in CONSTRUCTOR_ALIASES.items():
            if canonical in by_canonical_name:
                self.constructors[_normalize(alias)] = by_canonical_name[canonical]

    def _load_circuits(self) -> None:
        with (self.data_dir / "circuits.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                entry = {"circuitId": int(row["circuitId"]), "name": row["name"]}
                for key in (row["name"], row["location"], row["circuitRef"]):
                    norm_key = _normalize(key)
                    if norm_key and entry not in self.circuits[norm_key]:
                        self.circuits[norm_key].append(entry)

    def _load_races(self) -> None:
        with (self.data_dir / "races.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                year = int(row["year"])
                name = row["name"]
                entry = {"raceId": int(row["raceId"]), "name": name, "year": year}

                norm_name = _normalize(name)
                self.races[(norm_name, year)] = entry
                # Also index short "gp" form (e.g., "miami grand prix" -> "miami gp")
                if "grand prix" in norm_name:
                    self.races[(norm_name.replace("grand prix", "gp"), year)] = entry
    def extract(self, text: str) -> ExtractionOutput:
        norm = _normalize(text)
        entities = ExtractedEntities()

        # 1. Seasons & year ranges
        entities.season, entities.year_range = self._extract_years(text, norm)

        # 2. Race (Grand Prix + year)
        entities.race = self._extract_race(norm, entities.season)

        # 3. Constructors first (so we can mask team mentions before driver surname lookup)
        entities.constructors = self._extract_constructors(norm)

        # 4. Drivers (full name -> code -> surname -> fuzzy fallback)
        drivers, amb_term, amb_options = self._extract_drivers(
            text, norm, entities.constructors
        )
        entities.drivers = drivers

        # 5. Circuits
        entities.circuits = self._extract_circuits(norm)

        # 6. Pre-race features (for podium_prediction)
        entities.pre_race_features = self._extract_pre_race_features(norm)

        # Build ambiguity clarification if a surname matched multiple drivers
        if amb_term and amb_options:
            options_str = ", ".join(amb_options)
            return ExtractionOutput(
                entities=entities,
                needs_clarification=True,
                clarification_msg=f"Which '{amb_term}' do you mean: {options_str}?",
                ambiguous_options=amb_options,
            )

        return ExtractionOutput(entities=entities)

    def _extract_years(self, raw_text: str, norm: str) -> tuple[Optional[int], Optional[YearRange]]:
        # Range: "between 2014 and 2021", "from 2014 to 2021", "2014-2021"
        m = re.search(r"\b(?:between\s+|from\s+)?(19[5-9]\d|20[0-2]\d)\s*(?:and|to|-)\s*(19[5-9]\d|20[0-2]\d)\b", raw_text.lower())
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            return None, YearRange(start=min(start, end), end=max(start, end))

        # Open-ended: "before 2020"
        m = re.search(r"\bbefore\s+(19[5-9]\d|20[0-2]\d)\b", norm)
        if m:
            return None, YearRange(start=None, end=int(m.group(1)) - 1)

        # Open-ended: "after 2018" / "since 2019"
        m = re.search(r"\b(after|since)\s+(19[5-9]\d|20[0-2]\d)\b", norm)
        if m:
            year = int(m.group(2))
            start = year + 1 if m.group(1) == "after" else year
            return None, YearRange(start=start, end=None)

        # Single season
        m = re.search(r"\b(19[5-9]\d|20[0-2]\d)\b", norm)
        if m:
            return int(m.group(1)), None

        return None, None

    def _extract_race(self, norm: str, season: Optional[int]) -> Optional[dict[str, Any]]:
        if season is None:
            return None
        # Filter to races in that season and match longest race name first
        season_races = [
            (gp_name, entry)
            for (gp_name, yr), entry in self.races.items()
            if yr == season
        ]
        season_races.sort(key=lambda pair: len(pair[0]), reverse=True)
        for gp_name, entry in season_races:
            if re.search(rf"\b{re.escape(gp_name)}\b", norm):
                return entry
        return None

    def _extract_drivers(
        self,
        raw_text: str,
        norm: str,
        matched_constructors: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[list[dict[str, Any]], Optional[str], list[str]]:
        found: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        masked = norm

        # Pass 1: Full names (longest first) and mask them out so surnames don't re-match
        for full_name in self._sorted_driver_full_names:
            pattern = rf"\b{re.escape(full_name)}\b"
            if re.search(pattern, masked):
                entry = self.driver_full_names[full_name]
                if entry["driverId"] not in seen_ids:
                    found.append(entry)
                    seen_ids.add(entry["driverId"])
                masked = re.sub(pattern, " ", masked)

        # Mask out constructor mentions so they don't collide with driver surnames in Pass 3
        for c in matched_constructors or []:
            c_norm = _normalize(c["name"])
            if c_norm in CONSTRUCTOR_PRIORITY:
                masked = re.sub(rf"\b{re.escape(c_norm)}\b", " ", masked)
            else:
                # For founder-named teams (e.g., Prost, Stewart), only mask in team context
                masked = re.sub(
                    rf"\b(?:at|for|with|team)\s+{re.escape(c_norm)}\b", " ", masked
                )

        # Pass 2: Explicit uppercase 3-letter F1 codes (e.g., "HAM", "VER")
        for code in re.findall(r"\b[A-Z]{3}\b", raw_text):
            if code in CODE_STOPWORDS:
                continue
            matches = self.driver_codes.get(code)
            if matches and len(matches) == 1:
                entry = matches[0]
                if entry["driverId"] not in seen_ids:
                    found.append(entry)
                    seen_ids.add(entry["driverId"])

        # Pass 3: Surnames on remaining tokens
        amb_term: Optional[str] = None
        amb_options: list[str] = []

        for token in masked.split():
            if len(token) < 3 or token in SURNAME_STOPWORDS:
                continue
            matches = self.driver_surnames.get(token)
            if not matches:
                continue
            if len(matches) == 1:
                entry = matches[0]
                if entry["driverId"] not in seen_ids:
                    found.append(entry)
                    seen_ids.add(entry["driverId"])
            else:
                amb_term = token.title()
                amb_options = [m["name"] for m in matches]

        # Pass 4: Fuzzy typo fallback on surnames (only if nothing found and no ambiguity)
        if not found and not amb_term:
            surname_keys = [k for k in self.driver_surnames if k not in SURNAME_STOPWORDS]
            for token in masked.split():
                if len(token) < 5 or token in SURNAME_STOPWORDS:
                    continue
                hit = process.extractOne(token, surname_keys, scorer=fuzz.ratio, score_cutoff=88)
                if hit:
                    matched_key = hit[0]
                    matches = self.driver_surnames[matched_key]
                    if len(matches) == 1:
                        found.append(matches[0])
                        seen_ids.add(matches[0]["driverId"])
                    else:
                        amb_term = matched_key.title()
                        amb_options = [m["name"] for m in matches]
                    break

        return found, amb_term, amb_options

    def _extract_constructors(self, norm: str) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        masked = norm

        for key in self._sorted_constructor_keys:
            if len(key) < 3:
                continue
            pattern = rf"\b{re.escape(key)}\b"
            if re.search(pattern, masked):
                entry = self.constructors[key]
                if entry["constructorId"] not in seen_ids:
                    found.append(entry)
                    seen_ids.add(entry["constructorId"])
                masked = re.sub(pattern, " ", masked)

        return found

    def _extract_circuits(self, norm: str) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        masked = norm

        for key in self._sorted_circuit_keys:
            if len(key) < 3:
                continue
            pattern = rf"\b{re.escape(key)}\b"
            if re.search(pattern, masked):
                matches = self.circuits[key]
                # Take the first match (or most recent) for unambiguous cities
                entry = matches[0]
                if entry["circuitId"] not in seen_ids:
                    found.append(entry)
                    seen_ids.add(entry["circuitId"])
                masked = re.sub(pattern, " ", masked)

        return found

    def _extract_pre_race_features(self, norm: str) -> dict[str, Any]:
        features: dict[str, Any] = {}

        if re.search(r"\bfrom pole\b|\bon pole\b", norm):
            features["grid"] = 1
        else:
            m = re.search(r"\b(?:grid|starting|starts?|from)\s*(?:position\s*|pos\s*|p)?(\d{1,2})(?:st|nd|rd|th)?\b", norm)
            if m:
                features["grid"] = int(m.group(1))

        m = re.search(r"\b(?:qualified|qualifying|quali)\s*(?:position\s*|pos\s*|p)?(\d{1,2})(?:st|nd|rd|th)?\b", norm)
        if m:
            features["qualifying_pos"] = int(m.group(1))

        return features


if __name__ == "__main__":
    # ext = EntityExtractor()
    # print("Hamilton:", ext.driver_surnames["hamilton"])
    # print("Schumacher (ambiguous):", ext.driver_surnames["schumacher"])
    # print("redbull alias:", ext.constructors["redbull"])
    # print("Silverstone:", ext.circuits["silverstone"])
    # print("2024 Miami GP:", ext.races.get(("miami gp", 2024)))
    
    ext = EntityExtractor()
    print("Overlaps:", set(ext.constructors) & set(ext.driver_surnames))
    tests = [
        "How many wins did Hamilton have at Silverstone before 2020?",
        "How many wins did Schumacher have?",
        "How many wins did Michael Schumacher have?",
        "How reliable was redbull between 2014 and 2021?",
        "Who finished ahead more often, Norris or Ricciardo at McLaren?",
        "Predict Norris starting P3 at the 2024 Miami Grand Prix",
        "And in 2020?",
    ]
    for q in tests:
        res = ext.extract(q)
        print(f"\nQ: {q}")
        print("  Entities:", res.entities.to_dict())
        if res.needs_clarification:
            print("  Clarify :", res.clarification_msg)