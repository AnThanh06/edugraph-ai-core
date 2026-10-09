import pytest
import asyncio
from unittest.mock import patch, AsyncMock
from fastapi.testclient import TestClient
from app.main import app
from app.db.neo4j_client import neo4j_client

pytestmark = pytest.mark.integration

async def _secure_cleanup(session, course_id: str):
    if course_id != "__test__":
        raise RuntimeError("SECURITY VULNERABILITY")
    await session.run("MATCH (n) WHERE n.course_id = $course_id OR n.id = $course_id DETACH DELETE n", course_id=course_id)

@pytest.fixture(scope="module")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()

@pytest.mark.asyncio
async def test_api_course_version():
    await neo4j_client.connect()
    async with neo4j_client.driver.session() as s:
        await _secure_cleanup(s, "__test__")
        await s.run("MERGE (c:Course {id: '__test__'}) SET c.owner_id = 'user1' SET c.version = 0")
        
    client = TestClient(app)
    
    # 1. POST /courses/__test__/documents (Ingest) -> calls process_document_pipeline & run_prerequisite_pipeline
    with patch("app.concept_extraction.pipeline.process_document_pipeline", new=AsyncMock(return_value={"stats": {}})) as mock_extract:
        with patch("app.api.ingest.run_prerequisite_pipeline", new=AsyncMock()) as mock_prereq:
            # We must actually run the real save_ingestion_transaction to increment version, so let's call it manually 
            # instead of via API which relies on mocked extract.
            from app.db.repo import save_ingestion_transaction
            await save_ingestion_transaction("d1", "__test__", [], [], [])
            
            async with neo4j_client.driver.session() as s:
                v = await (await s.run("MATCH (c:Course {id: '__test__'}) RETURN c.version AS v")).single()
                assert v["v"] == 1
                
    # 2. DELETE /courses/__test__/documents/d1
    resp = client.delete("/courses/__test__/documents/d1", headers={"X-Internal-Key": "dummy_key", "X-User-Id": "user1"})
    assert resp.status_code == 200
    async with neo4j_client.driver.session() as s:
        v = await (await s.run("MATCH (c:Course {id: '__test__'}) RETURN c.version AS v")).single()
        assert v["v"] == 2
        
    # 3. POST /courses/__test__/prerequisites
    with patch("app.prerequisite.pipeline.run_prerequisite_pipeline", new=AsyncMock()) as mock_prereq:
        # Actually call the real save_prerequisite_edges
        from app.prerequisite.pipeline import save_prerequisite_edges
        await save_prerequisite_edges("__test__", [])
        
        async with neo4j_client.driver.session() as s:
            v = await (await s.run("MATCH (c:Course {id: '__test__'}) RETURN c.version AS v")).single()
            assert v["v"] == 3

    async with neo4j_client.driver.session() as s:
        await _secure_cleanup(s, "__test__")
