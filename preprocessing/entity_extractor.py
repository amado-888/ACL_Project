# Alias/surname/city resolution + missing/ambiguous checks

import csv
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from shared.config import PROJECT_ROOT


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


if __name__ == "__main__":
    ext = EntityExtractor()
    print("Hamilton:", ext.driver_surnames["hamilton"])
    print("Schumacher (ambiguous):", ext.driver_surnames["schumacher"])
    print("redbull alias:", ext.constructors["redbull"])
    print("Silverstone:", ext.circuits["silverstone"])
    print("2024 Miami GP:", ext.races.get(("miami gp", 2024)))