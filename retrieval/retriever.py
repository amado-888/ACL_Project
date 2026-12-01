from shared.intents import Intent
from shared.schemas import ExtractedEntities, RetrievalResult, GraphData
from retrieval.neo4j_client import Neo4jClient
from retrieval.cypher_templates import CYPHER_TEMPLATES, select_template
from neo4j.graph import Path

def _validate_entities(entities: ExtractedEntities):
    """Fail before DB access for malformed entity IDs or conflicting dates."""
    for records, key in ((entities.drivers, "driverId"),
                         (entities.constructors, "constructorId"),
                         (entities.circuits, "circuitId"),
                         ([entities.race] if entities.race is not None else [], "raceId")):
        for record in records:
            value = record.get(key) if isinstance(record, dict) else None
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid or missing {key}")
    years = [entities.season]
    if entities.year_range is not None:
        years.extend([entities.year_range.start, entities.year_range.end])
        if entities.season is not None:
            raise ValueError("Specify a season or a year range, not both")
    if any(y is not None and (type(y) is not int or not 1 <= y <= 9998) for y in years):
        raise ValueError("Invalid year")
    if entities.year_range is not None:
        a, b = entities.year_range.start, entities.year_range.end
        if a is not None and b is not None and a > b:
            raise ValueError("Invalid year range")
    if entities.race and entities.season is not None:
        race_year = entities.race.get("year")
        if race_year is not None and race_year != entities.season:
            raise ValueError("Race and season conflict")


def retrieve(
    intent: Intent,
    entities: ExtractedEntities,
    template_name: str | None = None,
    question: str = ""
) -> RetrievalResult:

    
    _validate_entities(entities)

    if template_name is None:
        template_name = select_template(intent, question, entities)

    if template_name not in CYPHER_TEMPLATES.get(intent, {}):
        raise ValueError("Template is not supported for this intent")

    if entities.year_range is not None and template_name not in {
        "constructor_reliability", "teammate_comparison", "driver_constructor_changes",
        "driver_wins_at_circuit", "driver_average_finish_at_circuit"
    }:
        raise ValueError("This template does not support a year range; choose a single season")

    if template_name in (
        "constructor_season_points",
        "constructor_season_wins",
        "constructor_season_podiums",
        "constructor_dnfs",
        "constructor_retirement_reasons"
    ):

        if len(entities.constructors) != 1 or entities.season is None:
            raise ValueError("Constructor and season are required")

        params = {
            "constructorId": entities.constructors[0]["constructorId"],
            "year": entities.season
        }

    elif template_name == "constructor_reliability":

        if len(entities.constructors) != 1:
            raise ValueError("Exactly one constructor is required")

        start = end = entities.season
        if entities.year_range is not None:
            start, end = entities.year_range.start, entities.year_range.end
        if start is None or end is None:
            raise ValueError("A season or a complete year range is required")
        params = {
            "constructorId": entities.constructors[0]["constructorId"],
            "start_year": start,
            "end_year": end
        }

    elif template_name == "constructor_comparison":
        if len(entities.constructors) != 2:
            raise ValueError("Exactly two constructors are required")

        if not entities.season:
            raise ValueError("Season is required")

        constructor1 = entities.constructors[0]["constructorId"]
        constructor2 = entities.constructors[1]["constructorId"]

        if constructor1 == constructor2:
            raise ValueError("Constructors must be different")

        params = {
            "constructor1Id": constructor1,
            "constructor2Id": constructor2,
            "year": entities.season
        }



    elif template_name in ("driver_season_comparison", "driver_race_comparison"):
        if len(entities.drivers) != 2:
            raise ValueError("Exactly two drivers are required")
        a, b = [d["driverId"] for d in entities.drivers]
        if a == b:
            raise ValueError("Drivers must be different")
        params = {"driver1Id": a, "driver2Id": b}
        if template_name == "driver_race_comparison":
            if not entities.race:
                raise ValueError("Race is required")
            params["raceId"] = entities.race["raceId"]
        else:
            if entities.season is None:
                raise ValueError("Season is required")
            params["year"] = entities.season

    elif template_name == "teammate_comparison":
        if len(entities.drivers) != 2:
            raise ValueError("Exactly two drivers are required")
        if entities.drivers[0]["driverId"] == entities.drivers[1]["driverId"]:
            raise ValueError("Drivers must be different")

        start_year = entities.season
        end_year = entities.season

        if entities.year_range:
            start_year = entities.year_range.start
            end_year = entities.year_range.end

        if (
            start_year is not None
            and end_year is not None
            and start_year > end_year
        ):
            raise ValueError("Invalid year range")

        params = {
            "driver1Id": entities.drivers[0]["driverId"],
            "driver2Id": entities.drivers[1]["driverId"],
            "start_year": start_year,
            "end_year": end_year
        }
    
    elif template_name in (
        "race_podium",
        "fastest_pit_stop",
        "race_grid_gains",
        "race_qualifying_top_three",
        "race_venue"
    ):


        if entities.race is None:
            raise ValueError("Race is required")

        params = {
            "raceId": entities.race["raceId"]
        }


    elif template_name in (
        "season_points_leader",
        "season_wins_leader",
        "season_constructor_points_leader"
    ):

        if entities.season is None:
            raise ValueError("Season is required")

        params = {
            "year": entities.season
        }


    elif template_name in ("driver_race_pit_stops", "driver_race_result", "driver_race_qualifying"):
        if len(entities.drivers) != 1:
            raise ValueError("Driver is required")

        if not entities.race:
            raise ValueError("Race is required")

        params = {
            "driverId": entities.drivers[0]["driverId"],
            "raceId": entities.race["raceId"]
        }


    elif template_name == "driver_constructor_changes":
        if (
            not entities.year_range
            or entities.year_range.start is None
            or entities.year_range.end is None
        ):
            raise ValueError("Two years are required")

        if entities.year_range.start >= entities.year_range.end:
            raise ValueError("Invalid year range")

        params = {
            "start_year": entities.year_range.start,
            "end_year": entities.year_range.end
        }


    elif template_name == "circuit_location":

        if len(entities.circuits) != 1:
            raise ValueError("Exactly one circuit is required")

        params = {
            "circuitId": entities.circuits[0]["circuitId"]
        }



    elif template_name in (
    "driver_wins_at_circuit",
    "driver_average_finish_at_circuit"
    ):


        if len(entities.drivers) != 1 or len(entities.circuits) != 1:
            raise ValueError("Driver and circuit are required")

        start = end = entities.season
        if entities.year_range is not None:
            start, end = entities.year_range.start, entities.year_range.end

        params = {
            "driverId": entities.drivers[0]["driverId"],
            "circuitId": entities.circuits[0]["circuitId"],
            "start_year": start,
            "before_date": f"{end + 1:04d}-01-01" if end is not None else None
        }

    elif template_name in {
        "driver_season_summary", "driver_season_podiums", "driver_pole_positions",
        "driver_average_pit_stop", "driver_season_pit_stops", "driver_dnfs",
        "driver_retirement_reasons"
    }:

        if len(entities.drivers) != 1 or entities.season is None:
            raise ValueError("Driver and season are required")

        params = {
            "driverId": entities.drivers[0]["driverId"],
            "year": entities.season
        }


    else:
        raise ValueError("No parameter mapping for this template")

    if entities.race is not None and "raceId" not in params:
        raise ValueError("This template does not support a specific race; clarify the requested scope")

    cypher = CYPHER_TEMPLATES[intent][template_name]

    client = Neo4jClient()


    graph_data = None

    try:
        raw_rows = client.execute_graph_query(cypher, params)

        graph_data = extract_graph_data(raw_rows)

        rows = [
            {
                key: value
                for key, value in row.items()
                if not isinstance(value, Path)
            }
            for row in raw_rows
        ]

        if not graph_data.nodes:
            graph_data = None

    finally:
        client.close()



    scope = "Grand Prix results only (excludes sprint races)."
    if template_name in {"driver_constructor_changes", "constructor_retirement_reasons", "driver_retirement_reasons"} and len(rows) == 100:
        scope += " Result cap reached (100 rows); additional rows may exist."
    if template_name == "driver_constructor_changes":
        scope += " Constructor IDs can differ due to rebrands or temporary appearances; not necessarily permanent transfers."
    elif intent == Intent.PIT_STOPS_AND_STRATEGY:
        scope += " Recorded pit stop duration, not stationary tire-change time; long records may include interruptions."
    elif intent == Intent.RETIREMENTS_AND_DNFS:
        scope += " Retirement counts use positionText R only."
    elif template_name == "driver_pole_positions":
        scope += " First qualifying position, not necessarily final starting grid pole."
    if template_name in {"constructor_comparison", "driver_season_comparison", "driver_race_comparison"} and len(rows) == 1:
        scope += " Only one requested entity has matching records; comparison is incomplete."
    if template_name == "race_grid_gains":
        scope += " Only positive gains with a valid grid and classified finish; ties sorted alphabetically."
    if template_name in {"driver_average_finish_at_circuit", "driver_race_result"}:
        scope += " Missing classified finishing positions are not treated as a finishing rank."
    return RetrievalResult(
        intent=intent,
        template_name=template_name,
        cypher=cypher,
        params=params,
        rows=rows,
        is_empty=len(rows) == 0,
        is_graph=bool(graph_data and graph_data.nodes),
        graph_data=graph_data,
        scope_note=scope
)



def extract_graph_data(rows) -> GraphData:

    nodes = {}
    edges = {}

    for row in rows:
        for path in row.values():

            if not isinstance(path, Path):
                continue

            for node in path.nodes:
                node_id = node.element_id
                label = sorted(node.labels)[0]
                props = dict(node)

                if label == "Driver":
                    name = f"{props.get('forename', '')} {props.get('surname', '')}".strip()
                else:
                    name = str(
                        props.get("name")
                        or props.get("constructor_name")
                        or props.get("circuit_name")
                        or props.get("resultId")
                        or props.get("eventId")
                        or props.get("qualifyId")
                        or node_id
                    )

                nodes[node_id] = {
                    "id": node_id,
                    "label": label,
                    "name": name
                }

            for rel in path.relationships:
                edges[rel.element_id] = {
                    "source": rel.start_node.element_id,
                    "target": rel.end_node.element_id,
                    "type": rel.type
                }

    statements = []

    for edge in edges.values():
        source = nodes[edge["source"]]
        target = nodes[edge["target"]]

        statements.append(
            f"({source['label']}:{source['name']})"
            f"-[:{edge['type']}]->"
            f"({target['label']}:{target['name']})"
        )

    return GraphData(
        nodes=list(nodes.values()),
        edges=list(edges.values()),
        statements=statements
    )


