
from neo4j import GraphDatabase
from shared.config import load_neo4j_config


class Neo4jClient:

    def __init__(self):
        config = load_neo4j_config()

        self.driver = GraphDatabase.driver(
            config["URI"],
            auth=(config["USERNAME"], config["PASSWORD"])
        )

    def verify_connection(self):
        self.driver.verify_connectivity()

    def execute_query(self, query, params=None):
        with self.driver.session() as session:
            result = session.run(query, params or {})
            return [record.data() for record in result]
    
    def execute_graph_query(self, query, params=None):
        with self.driver.session() as session:
            result = session.run(query, params or {})
            return [dict(record) for record in result]


    def close(self):
        self.driver.close()
