
from shared.intents import Intent

CYPHER_TEMPLATES = {
    Intent.DRIVER_PERFORMANCE: {
        "driver_season_summary": """
            MATCH (s:Season {year: $year})
                  <-[:IN_SEASON]-(r:Race)
                  <-[:FOR_RACE]-(res:Result)
                  -[:BY_DRIVER]->(d:Driver)
            WHERE d.driverId = $driverId
            RETURN
                d.forename + ' ' + d.surname AS Driver,
                s.year AS Season,
                SUM(res.points) AS Points,
                SUM(CASE WHEN res.position = 1
                    THEN 1 ELSE 0 END) AS Wins
        """,

        "driver_season_podiums": """
            MATCH (s:Season {year: $year})
                  <-[:IN_SEASON]-(r:Race)
                  <-[:FOR_RACE]-(res:Result)
                  -[:BY_DRIVER]->(d:Driver)
            WHERE d.driverId = $driverId
            RETURN
                d.forename + ' ' + d.surname AS Driver,
                s.year AS Season,
                SUM(CASE WHEN res.position IN [1, 2, 3]
                    THEN 1 ELSE 0 END) AS Podiums
        """,
            "driver_wins_at_circuit": """
                MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)
                    -[:FOR_RACE]->(r:Race)
                    -[:AT_CIRCUIT]->(c:Circuit)
                WHERE d.driverId = $driverId
                AND c.circuitId = $circuitId
                AND ($before_date IS NULL OR r.date < date($before_date))
                AND ($start_year IS NULL OR r.year >= $start_year)
                RETURN
                    d.forename + ' ' + d.surname AS Driver,
                    c.circuit_name AS Circuit,
                    COUNT(res) AS Entries,
                    SUM(CASE WHEN res.position = 1
                        THEN 1 ELSE 0 END) AS Wins
            """,

            "driver_average_finish_at_circuit": """
                MATCH (d:Driver {driverId: $driverId})
                    <-[:BY_DRIVER]-(res:Result)
                    -[:FOR_RACE]->(r:Race)
                    -[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})

                WHERE ($before_date IS NULL OR r.date < date($before_date))
                AND ($start_year IS NULL OR r.year >= $start_year)
                AND res.position IS NOT NULL

                RETURN
                    d.forename + ' ' + d.surname AS Driver,
                    c.circuit_name AS Circuit,
                    COUNT(res) AS Classified_Entries,
                    ROUND(AVG(res.position), 2) AS Average_Finish
            """


    },

    Intent.CONSTRUCTOR_PERFORMANCE: {
        "constructor_season_points": """
            MATCH (c:Constructor)
                <-[:FOR_CONSTRUCTOR]-(res:Result)
                -[:FOR_RACE]->(r:Race)
                -[:IN_SEASON]->(s:Season)
            WHERE c.constructorId = $constructorId
            AND s.year = $year
            RETURN
                c.constructor_name AS Constructor,
                s.year AS Season,
                SUM(res.points) AS Points
        """,
            "constructor_reliability": """
                MATCH (c:Constructor)
                    <-[:FOR_CONSTRUCTOR]-(res:Result)
                    -[:FOR_RACE]->(r:Race)
                    -[:IN_SEASON]->(s:Season)
                WHERE c.constructorId = $constructorId
                AND s.year >= $start_year
                AND s.year <= $end_year
                MATCH (res)-[:HAS_STATUS]->(st:Status)
                WITH
                    c.constructor_name AS Constructor,
                    COUNT(res) AS Entries,
                    SUM(CASE
                        WHEN st.status = 'Finished'
                        OR st.status STARTS WITH '+'
                        THEN 1 ELSE 0
                    END) AS Classified
                RETURN
                    Constructor,
                    Entries,
                    Classified,
                    toFloat(Classified) / Entries AS Reliability
                LIMIT 1
            """,

            "constructor_season_wins": """
                MATCH (c:Constructor {constructorId: $constructorId})
                    <-[:FOR_CONSTRUCTOR]-(res:Result)
                    -[:FOR_RACE]->(r:Race)
                    -[:IN_SEASON]->(s:Season {year: $year})
                RETURN
                    c.constructor_name AS Constructor,
                    s.year AS Season,
                    COUNT(DISTINCT CASE
                        WHEN res.position = 1 THEN r
                    END) AS Wins
            """
    },

    Intent.HEAD_TO_HEAD: {
        
        "teammate_comparison": """
            MATCH (d1:Driver {driverId: $driver1Id})
                <-[:BY_DRIVER]-(res1:Result)
                -[:FOR_RACE]->(r:Race)
                <-[:FOR_RACE]-(res2:Result)
                -[:BY_DRIVER]->(d2:Driver {driverId: $driver2Id})

            MATCH (res1)-[:FOR_CONSTRUCTOR]->(c:Constructor)
                <-[:FOR_CONSTRUCTOR]-(res2)

            WHERE ($start_year IS NULL OR r.year >= $start_year)
            AND ($end_year IS NULL OR r.year <= $end_year)

            RETURN
                d1.forename + ' ' + d1.surname AS Driver1,
                d2.forename + ' ' + d2.surname AS Driver2,
                c.constructor_name AS Constructor,
                COUNT(DISTINCT r) AS Shared_Races,
                SUM(CASE
                    WHEN res1.positionOrder < res2.positionOrder
                    THEN 1 ELSE 0
                END) AS Driver1_Ahead,
                SUM(CASE
                    WHEN res2.positionOrder < res1.positionOrder
                    THEN 1 ELSE 0
                END) AS Driver2_Ahead

            ORDER BY Shared_Races DESC, Constructor ASC
            LIMIT 50
        """,

        "constructor_comparison": """
            MATCH (c:Constructor)
                <-[:FOR_CONSTRUCTOR]-(res:Result)
                -[:FOR_RACE]->(r:Race)
                -[:IN_SEASON]->(s:Season {year: $year})
            WHERE c.constructorId IN [
                $constructor1Id, $constructor2Id
            ]
            RETURN
                c.constructor_name AS Constructor,
                SUM(res.points) AS Points,
                COUNT(DISTINCT CASE
                    WHEN res.position = 1 THEN r
                END) AS Wins,
                SUM(CASE
                    WHEN res.position IN [1, 2, 3] THEN 1
                    ELSE 0
                END) AS Podiums
            ORDER BY Points DESC, Constructor ASC
            LIMIT 2
        """

    },

    Intent.RACE_AND_CIRCUIT_FACTS: {
        "race_podium": """
            MATCH p = (r:Race {raceId: $raceId})
                    <-[:FOR_RACE]-(res:Result)
                    -[:BY_DRIVER]->(d:Driver)

            MATCH p2 = (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)

            WHERE res.position IN [1, 2, 3]

            RETURN
                res.position AS Position,
                d.forename + ' ' + d.surname AS Driver,
                c.constructor_name AS Constructor,
                res.points AS Points,
                p,
                p2

            ORDER BY Position ASC
            LIMIT 3
        """,

            "circuit_location": """
                MATCH (c:Circuit {circuitId: $circuitId})
                RETURN
                    c.circuit_name AS Circuit,
                    c.circuit_loc AS Location,
                    c.circuit_country AS Country
                LIMIT 1
            """
    },

    Intent.QUALIFYING_AND_GRID: {
        "driver_pole_positions": """
            MATCH (d:Driver)<-[:BY_DRIVER]-(q:Qualifying)
                -[:FOR_RACE]->(r:Race)
                -[:IN_SEASON]->(s:Season)
            WHERE d.driverId = $driverId
            AND s.year = $year
            RETURN
                d.forename + ' ' + d.surname AS Driver,
                s.year AS Season,
                COUNT(q) AS Qualifying_Entries,
                SUM(CASE WHEN q.position = 1
                    THEN 1 ELSE 0 END) AS Poles
        """,
            "race_grid_gains": """
                MATCH p = (r:Race {raceId: $raceId})
                        <-[:FOR_RACE]-(res:Result)
                        -[:BY_DRIVER]->(d:Driver)
                WHERE res.grid > 0
                AND res.position IS NOT NULL
                AND res.grid > res.position
                RETURN
                    d.forename + ' ' + d.surname AS Driver,
                    res.grid AS Starting_Position,
                    res.position AS Finishing_Position,
                    res.grid - res.position AS Positions_Gained,
                    p
                ORDER BY Positions_Gained DESC, Driver ASC
                LIMIT 1
            """,

            "race_qualifying_top_three": """
                MATCH p = (r:Race {raceId: $raceId})
                        <-[:FOR_RACE]-(q:Qualifying)
                        -[:BY_DRIVER]->(d:Driver)

                WHERE q.position IN [1, 2, 3]

                RETURN
                    d.forename + ' ' + d.surname AS Driver,
                    q.position AS Qualifying_Position,
                    p

                ORDER BY Qualifying_Position ASC
                LIMIT 3
            """


    },

    Intent.PIT_STOPS_AND_STRATEGY: {
        "fastest_pit_stop": """
            MATCH (r:Race {raceId: $raceId})
                <-[:FOR_RACE]-(p:PitStop)
                -[:BY_DRIVER]->(d:Driver)
            WHERE p.milliseconds > 0
            RETURN
                d.forename + ' ' + d.surname AS Driver,
                p.lap AS Lap,
                p.stop AS Stop,
                p.milliseconds AS Milliseconds,
                p.milliseconds / 1000.0 AS Duration_Seconds
            ORDER BY Milliseconds ASC, p.eventId ASC
            LIMIT 1
        """,
            "driver_average_pit_stop": """
                MATCH (d:Driver {driverId: $driverId})
                    <-[:BY_DRIVER]-(p:PitStop)
                    -[:FOR_RACE]->(r:Race)
                    -[:IN_SEASON]->(s:Season {year: $year})
                WHERE p.milliseconds > 0
                RETURN
                    d.forename + ' ' + d.surname AS Driver,
                    s.year AS Season,
                    COUNT(p) AS Total_Pit_Stops,
                    ROUND(AVG(p.milliseconds) / 1000.0, 2)
                        AS Average_Duration_Seconds
            """,

        "driver_race_pit_stops": """
            MATCH (d:Driver {driverId: $driverId})
                <-[:BY_DRIVER]-(p:PitStop)
                -[:FOR_RACE]->(r:Race {raceId: $raceId})

            RETURN
                d.forename + ' ' + d.surname AS Driver,
                r.name AS Race,
                r.year AS Season,
                COUNT(DISTINCT p) AS Total_Pit_Stops,
                MIN(CASE WHEN p.milliseconds > 0 THEN p.milliseconds END) / 1000.0 AS Fastest_Stop_Seconds,
                MAX(CASE WHEN p.milliseconds > 0 THEN p.milliseconds END) / 1000.0 AS Longest_Stop_Seconds,
                ROUND(AVG(CASE WHEN p.milliseconds > 0 THEN p.milliseconds END) / 1000.0, 2) AS Average_Duration_Seconds
        """


    },

    Intent.SEASON_AND_HISTORY: {
        "season_points_leader": """
            MATCH (s:Season {year: $year})
                <-[:IN_SEASON]-(r:Race)
                <-[:FOR_RACE]-(res:Result)
                -[:BY_DRIVER]->(d:Driver)
            RETURN
                d.forename + ' ' + d.surname AS Driver,
                s.year AS Season,
                SUM(res.points) AS Points,
                SUM(CASE WHEN res.position = 1
                    THEN 1 ELSE 0 END) AS Wins
            ORDER BY Points DESC, Driver ASC
            LIMIT 1
        """,
        "season_wins_leader": """
            MATCH (s:Season {year: $year})
                <-[:IN_SEASON]-(r:Race)
                <-[:FOR_RACE]-(res:Result)
                -[:BY_DRIVER]->(d:Driver)
            WHERE res.position = 1
            RETURN
                d.forename + ' ' + d.surname AS Driver,
                s.year AS Season,
                COUNT(DISTINCT r) AS Wins
            ORDER BY Wins DESC, Driver ASC
            LIMIT 1
        """,

        "driver_constructor_changes": """
            MATCH (d:Driver)
                <-[:BY_DRIVER]-(res1:Result)
                -[:FOR_RACE]->(r1:Race {year: $start_year})

            MATCH (res1)-[:FOR_CONSTRUCTOR]->(c1:Constructor)

            MATCH (d)<-[:BY_DRIVER]-(res2:Result)
                -[:FOR_RACE]->(r2:Race {year: $end_year})

            MATCH (res2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)

            WHERE c1 <> c2

            RETURN DISTINCT
                d.forename + ' ' + d.surname AS Driver,
                c1.constructor_name AS Previous_Constructor,
                c2.constructor_name AS New_Constructor

            ORDER BY Driver ASC,
                    Previous_Constructor ASC,
                    New_Constructor ASC
            LIMIT 100
        """


    },

    Intent.RETIREMENTS_AND_DNFS: {
        "driver_dnfs": """
            MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)
                -[:FOR_RACE]->(r:Race)
                -[:IN_SEASON]->(s:Season)
            MATCH (res)-[:HAS_STATUS]->(st:Status)
            WHERE d.driverId = $driverId
            AND s.year = $year
            RETURN
                d.forename + ' ' + d.surname AS Driver,
                s.year AS Season,
                COUNT(res) AS Entries,
                SUM(CASE WHEN res.positionText = 'R'
                    THEN 1 ELSE 0 END) AS DNFs,
                COLLECT(CASE WHEN res.positionText = 'R'
                    THEN st.status END) AS Reasons
        """,
        "constructor_dnfs": """
            MATCH (c:Constructor {constructorId: $constructorId})
                <-[:FOR_CONSTRUCTOR]-(res:Result)
                -[:FOR_RACE]->(r:Race)
                -[:IN_SEASON]->(s:Season {year: $year})

            RETURN
                c.constructor_name AS Constructor,
                s.year AS Season,
                COUNT(res) AS Total_Entries,
                SUM(CASE
                    WHEN res.positionText = 'R' THEN 1
                    ELSE 0
                END) AS DNFs
        """,
        "constructor_retirement_reasons": """
            MATCH (c:Constructor {constructorId: $constructorId})
                <-[:FOR_CONSTRUCTOR]-(res:Result)
                -[:FOR_RACE]->(r:Race)
                -[:IN_SEASON]->(s:Season {year: $year})

            MATCH (res)-[:HAS_STATUS]->(st:Status)

            WHERE res.positionText = 'R'

            RETURN
                c.constructor_name AS Constructor,
                st.status AS Reason,
                COUNT(res) AS Occurrences

            ORDER BY Occurrences DESC, Reason ASC
            LIMIT 100
        """


    }


}



CYPHER_TEMPLATES[Intent.CONSTRUCTOR_PERFORMANCE].update({
    'constructor_season_podiums': """
        MATCH (c:Constructor {constructorId: $constructorId})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season {year: $year})
        RETURN c.constructor_name AS Constructor, s.year AS Season, SUM(CASE WHEN res.position IN [1,2,3] THEN 1 ELSE 0 END) AS Podiums
    """,
})

CYPHER_TEMPLATES[Intent.HEAD_TO_HEAD].update({
    'driver_season_comparison': """
        MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season {year: $year})
        WHERE d.driverId IN [$driver1Id,$driver2Id]
        RETURN d.forename + ' ' + d.surname AS Driver, SUM(res.points) AS Points, SUM(CASE WHEN res.position=1 THEN 1 ELSE 0 END) AS Wins, SUM(CASE WHEN res.position IN [1,2,3] THEN 1 ELSE 0 END) AS Podiums
        ORDER BY Points DESC, Driver ASC
            LIMIT 2
        """,
    'driver_race_comparison': """
        MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race {raceId: $raceId})
        WHERE d.driverId IN [$driver1Id,$driver2Id]
        RETURN d.forename + ' ' + d.surname AS Driver, res.grid AS Starting_Position, res.position AS Finishing_Position, res.points AS Points
        ORDER BY res.positionOrder ASC, Driver ASC
            LIMIT 10
        """,
})

CYPHER_TEMPLATES[Intent.RACE_AND_CIRCUIT_FACTS].update({
    'race_venue': """
        MATCH p = (r:Race {raceId: $raceId})-[:AT_CIRCUIT]->(c:Circuit)
        RETURN r.name AS Race, r.year AS Season, c.circuit_name AS Circuit, c.circuit_country AS Country, p
            LIMIT 1
        """,
    'driver_race_result': """
        MATCH p = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race {raceId: $raceId})
        RETURN d.forename + ' ' + d.surname AS Driver, res.position AS Finishing_Position, res.positionText AS Position_Text, res.points AS Points, p
            LIMIT 10
        """,
})

CYPHER_TEMPLATES[Intent.QUALIFYING_AND_GRID].update({
    'driver_race_qualifying': """
        MATCH p = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(r:Race {raceId: $raceId})
        RETURN d.forename + ' ' + d.surname AS Driver, q.position AS Qualifying_Position, p
            LIMIT 10
        """,
})

CYPHER_TEMPLATES[Intent.PIT_STOPS_AND_STRATEGY].update({
    'driver_season_pit_stops': """
        MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season {year: $year})
        WHERE p.milliseconds > 0
        RETURN d.forename + ' ' + d.surname AS Driver, s.year AS Season, COUNT(DISTINCT p) AS Total_Pit_Stops
    """,
})

CYPHER_TEMPLATES[Intent.SEASON_AND_HISTORY].update({
    'season_constructor_points_leader': """
        MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season {year: $year})
        RETURN c.constructor_name AS Constructor, SUM(res.points) AS Points
        ORDER BY Points DESC, Constructor ASC LIMIT 1
    """,
})

CYPHER_TEMPLATES[Intent.RETIREMENTS_AND_DNFS].update({
    'driver_retirement_reasons': """
        MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season {year: $year})
        MATCH (res)-[:HAS_STATUS]->(st:Status)
        WHERE res.positionText = 'R'
        RETURN d.forename + ' ' + d.surname AS Driver, st.status AS Reason, COUNT(res) AS Occurrences
        ORDER BY Occurrences DESC, Reason ASC
            LIMIT 100
        """,
})

def select_template(intent: Intent, question: str, entities=None) -> str:
    q = question.lower()
    def has(*words):
        return any(word in q for word in words)
    drivers = getattr(entities, "drivers", []) or []
    constructors = getattr(entities, "constructors", []) or []
    circuits = getattr(entities, "circuits", []) or []
    race = getattr(entities, "race", None)
    season = getattr(entities, "season", None)
    if intent == Intent.DRIVER_PERFORMANCE:
        if has("average", "mean") and has("finish"):
            return "driver_average_finish_at_circuit"
        if has("win", "won", "victor") and (circuits or (entities is None and has("circuit", "at "))):
            return "driver_wins_at_circuit"
        if has("podium"):
            return "driver_season_podiums"
        if has("point", "win", "won", "victor"):
            return "driver_season_summary"
    elif intent == Intent.CONSTRUCTOR_PERFORMANCE:
        if has("reliab", "completion rate"):
            return "constructor_reliability"
        if has("podium"):
            return "constructor_season_podiums"
        if has("win", "won", "victor"):
            return "constructor_season_wins"
        if has("point"):
            return "constructor_season_points"
    elif intent == Intent.HEAD_TO_HEAD:
        if entities is None:
            return "teammate_comparison"
        if len(constructors) == 2 and not drivers:
            return "constructor_comparison"
        if len(drivers) == 2 and not constructors:
            if has("teammate", "shared race"):
                return "teammate_comparison"
            if race:
                return "driver_race_comparison"
            if season is not None and has("point", "podium", "win", "victor"):
                return "driver_season_comparison"
            return "teammate_comparison"
        raise ValueError("Head-to-head comparison requires either two drivers or two constructors")
    elif intent == Intent.RACE_AND_CIRCUIT_FACTS:
        if drivers and race and has("finish", "result", "point", "podium", "win", "won"):
            return "driver_race_result"
        if has("winner", "won", "podium"):
            return "race_podium"
        if has("where", "located", "location", "country", "city", "venue", "held", "hosted"):
            return "race_venue" if race else "circuit_location"
    elif intent == Intent.QUALIFYING_AND_GRID:
        if has("gained", "gain", "places made up", "positions made up"):
            return "race_grid_gains"
        if drivers and race and has("qualif", "pole"):
            return "driver_race_qualifying"
        if has("top three", "top 3", "top-three"):
            return "race_qualifying_top_three"
        if has("pole", "qualified first"):
            return "driver_pole_positions"
    elif intent == Intent.PIT_STOPS_AND_STRATEGY:
        if has("average", "mean"):
            return "driver_race_pit_stops" if drivers and race else "driver_average_pit_stop"
        if has("fastest", "quickest", "longest"):
            if drivers and race:
                return "driver_race_pit_stops"
            if has("longest") or drivers:
                raise ValueError("A driver and race are required for this pit stop comparison")
            return "fastest_pit_stop"
        if has("how many", "number of", "total pit stops"):
            return "driver_season_pit_stops" if season is not None and not race else "driver_race_pit_stops"
    elif intent == Intent.SEASON_AND_HISTORY:
        if has("changed", "switched", "transferred"):
            return "driver_constructor_changes"
        if has("point") and has("constructor", "team"):
            return "season_constructor_points_leader"
        if has("win", "won", "victor"):
            return "season_wins_leader"
        if has("point"):
            return "season_points_leader"
    elif intent == Intent.RETIREMENTS_AND_DNFS:
        reasons = has("reason", "cause", "why")
        if entities is None:
            if has("retir", "dnf", "finish") or reasons:
                return "driver_retirement_reasons" if reasons else "driver_dnfs"
        elif len(constructors) == 1 and not drivers and (reasons or has("retir", "dnf", "finish")):
            return "constructor_retirement_reasons" if reasons else "constructor_dnfs"
        elif len(drivers) == 1 and not constructors and (reasons or has("retir", "dnf", "finish")):
            return "driver_retirement_reasons" if reasons else "driver_dnfs"
        else:
            raise ValueError("Exactly one driver or constructor is required")
    raise ValueError("No matching template for this question")
