import asyncio
from app.db.neo4j_client import neo4j_client

async def q():
    await neo4j_client.connect()
    try:
        async with neo4j_client.driver.session() as s:
            rec = await s.run('MATCH (d:Document {id: "demo-sql-doc-2"}) RETURN d.status AS status, d.progress AS progress, d.updated_at AS updated_at, d.error AS error')
            print("Doc:", await rec.data())
            rec2 = await s.run('MATCH (c:Concept {course_id: "demo-sql"}) RETURN count(c) AS concepts')
            print("Concepts:", await rec2.data())
            rec3 = await s.run('MATCH (:Concept {course_id: "demo-sql"})-[r:PREREQUISITE_OF]->() RETURN count(r) AS prereqs')
            print("Prereq edges:", await rec3.data())
    finally:
        await neo4j_client.close()

if __name__ == "__main__":
    asyncio.run(q())
