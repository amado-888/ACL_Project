from enum import Enum

class Intent(str, Enum):
    DRIVER_PERFORMANCE = "driver_performance"
    CONSTRUCTOR_PERFORMANCE = "constructor_performance"
    HEAD_TO_HEAD = "head_to_head"
    RACE_AND_CIRCUIT_FACTS = "race_and_circuit_facts"
    QUALIFYING_AND_GRID = "qualifying_and_grid"
    PIT_STOPS_AND_STRATEGY = "pit_stops_and_strategy"
    SEASON_AND_HISTORY = "season_and_history"
    RETIREMENTS_AND_DNFS = "retirements_and_dnfs"
    PODIUM_PREDICTION = "podium_prediction"
    OUT_OF_SCOPE = "out_of_scope"