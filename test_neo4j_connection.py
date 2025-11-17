from neo4j import GraphDatabase

NEO4J_URI = "bolt://127.0.0.1:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "Hideow34"

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASS),
    encrypted=False
)

with driver.session(database="neo4j") as session:
    result = session.run("RETURN 1 AS n")
    print("Result:", result.single()["n"])

driver.close()
