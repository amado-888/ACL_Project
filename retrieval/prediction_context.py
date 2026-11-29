
from retrieval.neo4j_client import Neo4jClient


def get_driver_history(driver_id: int, race_id: int, *, client=None) -> dict:
    query = """
        MATCH (target:Race {raceId: $raceId})

        MATCH (d:Driver {driverId: $driverId})
              <-[:BY_DRIVER]-(res:Result)
              -[:FOR_RACE]->(r:Race)

        WHERE r.date < target.date

        RETURN
            COUNT(DISTINCT r) AS Previous_Races,

            SUM(CASE
                WHEN res.position = 1 THEN 1
                ELSE 0
            END) AS Previous_Wins,

            SUM(CASE
                WHEN res.position IN [1, 2, 3] THEN 1
                ELSE 0
            END) AS Previous_Podiums,

            COALESCE(SUM(res.points), 0) AS Previous_Points,

            AVG(res.position) AS Average_Finish
    """

    owns_client = client is None
    if owns_client:
        client = Neo4jClient()

    try:
        rows = client.execute_query(
            query,
            {
                "driverId": driver_id,
                "raceId": race_id
            }
        )

        return rows[0] if rows else {}

    finally:
        if owns_client:
            client.close()


def get_circuit_history(driver_id: int, race_id: int, *, client=None) -> dict:
    query = """
        MATCH (target:Race {raceId: $raceId})
              -[:AT_CIRCUIT]->(c:Circuit)

        MATCH (d:Driver {driverId: $driverId})
              <-[:BY_DRIVER]-(res:Result)
              -[:FOR_RACE]->(r:Race)
              -[:AT_CIRCUIT]->(c)

        WHERE r.date < target.date

        RETURN
            c.circuit_name AS Circuit,

            COUNT(DISTINCT r) AS Previous_Entries,

            SUM(CASE
                WHEN res.position = 1 THEN 1
                ELSE 0
            END) AS Previous_Wins,

            SUM(CASE
                WHEN res.position IN [1, 2, 3] THEN 1
                ELSE 0
            END) AS Previous_Podiums,

            AVG(res.position) AS Average_Finish
    """

    owns_client = client is None
    if owns_client:
        client = Neo4jClient()

    try:
        rows = client.execute_query(
            query,
            {
                "driverId": driver_id,
                "raceId": race_id
            }
        )

        return rows[0] if rows else {}

    finally:
        if owns_client:
            client.close()



def get_recent_form(driver_id: int, race_id: int, *, client=None) -> dict:
    query = """
        MATCH (target:Race {raceId: $raceId})

        MATCH (d:Driver {driverId: $driverId})
              <-[:BY_DRIVER]-(res:Result)
              -[:FOR_RACE]->(r:Race)

        WHERE r.date < target.date

        WITH res, r
        ORDER BY r.date DESC, r.raceId DESC
        LIMIT 5

        RETURN
            COUNT(res) AS Recent_Races,

            SUM(CASE
                WHEN res.position = 1 THEN 1
                ELSE 0
            END) AS Recent_Wins,

            SUM(CASE
                WHEN res.position IN [1, 2, 3] THEN 1
                ELSE 0
            END) AS Recent_Podiums,

            SUM(res.points) AS Recent_Points,

            AVG(res.position) AS Average_Finish
    """

    owns_client = client is None
    if owns_client:
        client = Neo4jClient()

    try:
        rows = client.execute_query(
            query,
            {
                "driverId": driver_id,
                "raceId": race_id
            }
        )

        return rows[0] if rows else {}

    finally:
        if owns_client:
            client.close()


def get_constructor_history(constructor_id: int, race_id: int, *, client=None) -> dict:
    query = """
        MATCH (target:Race {raceId: $raceId})

        MATCH (c:Constructor {constructorId: $constructorId})
              <-[:FOR_CONSTRUCTOR]-(res:Result)
              -[:FOR_RACE]->(r:Race)

        WHERE r.date < target.date
          AND r.year = target.year

        RETURN
            c.constructor_name AS Constructor,

            COUNT(DISTINCT r) AS Previous_Races,

            COUNT(DISTINCT CASE
                WHEN res.position = 1 THEN r
            END) AS Previous_Wins,

            SUM(CASE
                WHEN res.position IN [1, 2, 3] THEN 1
                ELSE 0
            END) AS Previous_Podiums,

            SUM(res.points) AS Previous_Points,

            AVG(res.position) AS Average_Finish
    """

    owns_client = client is None
    if owns_client:
        client = Neo4jClient()

    try:
        rows = client.execute_query(
            query,
            {
                "constructorId": constructor_id,
                "raceId": race_id
            }
        )

        return rows[0] if rows else {}

    finally:
        if owns_client:
            client.close()



def get_prediction_context(driver_id: int, constructor_id: int, race_id: int) -> dict:
    """Validate identities and reuse one driver; never use the target race result."""
    if any(type(x) is not int or x <= 0 for x in (driver_id, constructor_id, race_id)):
        raise ValueError("Driver, constructor and race IDs must be positive integers")
    client = Neo4jClient()
    try:
        exists = client.execute_query("""
            MATCH (d:Driver {driverId: $driverId})
            MATCH (c:Constructor {constructorId: $constructorId})
            MATCH (r:Race {raceId: $raceId})
            WHERE r.date IS NOT NULL
            RETURN 1 AS valid LIMIT 1
        """, {"driverId": driver_id, "constructorId": constructor_id, "raceId": race_id})
        if not exists:
            raise ValueError("Unknown driver, constructor or target race (or missing race date)")
        return {
            "driver_history": get_driver_history(driver_id, race_id, client=client),
            "circuit_history": get_circuit_history(driver_id, race_id, client=client),
            "recent_form": get_recent_form(driver_id, race_id, client=client),
            "constructor_history": get_constructor_history(constructor_id, race_id, client=client),
        }
    finally:
        client.close()
