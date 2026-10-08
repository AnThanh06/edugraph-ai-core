import pytest
from neo4j import AsyncGraphDatabase
from app.db.neo4j_client import neo4j_client

@pytest.mark.asyncio
async def test_cypher_plan_no_cartesian():
    # Câu query mới đã được tách thành 5 câu riêng rẽ, mình sẽ test 1 câu phức tạp nhất là MERGE mentions
    query_mentions = """
    EXPLAIN
    UNWIND $mentions AS m
    MATCH (chunk:Chunk {id: m.chunk_id})
    MATCH (concept:Concept {course_key: m.course_key})
    MERGE (chunk)-[r:MENTIONS {start: m.start, end: m.end}]->(concept)
    SET r.is_evidence = m.is_evidence, r.count = m.count
    """
    await neo4j_client.connect()
    async with neo4j_client.driver.session() as session:
        result = await session.run(query_mentions, mentions=[])
        summary = await result.consume()
        
        def search_plan(node):
            res = [node.get("operatorType")]
            for child in node.get("children", []):
                res.extend(search_plan(child))
            return res
            
        ops = search_plan(summary.plan)
        # Bắt buộc không được có CartesianProduct
        assert "CartesianProduct" not in ops, f"Found CartesianProduct in execution plan! Ops: {ops}"
        
    await neo4j_client.close()
