
from retrieval.neo4j_client import Neo4jClient


def get_driver_history(driver_id: int, race_id: int) -> dict:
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
        client.close()


def get_circuit_history(driver_id: int, race_id: int) -> dict:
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
        client.close()



def get_recent_form(driver_id: int, race_id: int) -> dict:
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
        client.close()


def get_constructor_history(constructor_id: int, race_id: int) -> dict:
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
        client.close()



def get_prediction_context(
    driver_id: int,
    constructor_id: int,
    race_id: int
) -> dict:

    return {
        "driver_history": get_driver_history(
            driver_id, race_id
        ),
        "circuit_history": get_circuit_history(
            driver_id, race_id
        ),
        "recent_form": get_recent_form(
            driver_id, race_id
        ),
        "constructor_history": get_constructor_history(
            constructor_id, race_id
        )
    }
