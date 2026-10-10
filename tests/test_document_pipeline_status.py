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
async def test_document_pipeline_status():
    await neo4j_client.connect()
    async with neo4j_client.driver.session() as s:
        await _secure_cleanup(s, "__test__")
        await s.run("MERGE (c:Course {id: '__test__'}) SET c.owner_id = 'user1'")
        
    client = TestClient(app)
    
    # 1. Test failure in prereq -> FAILED with error
    with patch("app.concept_extraction.pipeline.process_document_pipeline", new=AsyncMock()) as mock_extract:
        with patch("app.prerequisite.pipeline.run_prerequisite_pipeline", new=AsyncMock(side_effect=Exception("Prereq Error"))) as mock_prereq:
            resp = client.post("/courses/__test__/documents", headers={"X-Internal-Key": "dummy_key", "X-User-Id": "user1"}, files={"file": ("test.pdf", b"dummy")})
            assert resp.status_code == 202
            doc_id = resp.json()["doc_id"]
            
            # Wait a bit for bg task
            await asyncio.sleep(0.5)
            
            # Check doc status
            async with neo4j_client.driver.session() as s:
                doc = await (await s.run("MATCH (d:Document {id: $id}) RETURN d.status AS st, d.error AS err", id=doc_id)).single()
                assert doc["st"] == "FAILED"
                assert "Prereq Error" in doc["err"]
                
    # 2. Test success -> DONE
    with patch("app.concept_extraction.pipeline.process_document_pipeline", new=AsyncMock()) as mock_extract:
        with patch("app.prerequisite.pipeline.run_prerequisite_pipeline", new=AsyncMock()) as mock_prereq:
            resp = client.post("/courses/__test__/documents", headers={"X-Internal-Key": "dummy_key", "X-User-Id": "user1"}, files={"file": ("test.pdf", b"dummy")})
            doc_id2 = resp.json()["doc_id"]
            
            await asyncio.sleep(0.5)
            
            async with neo4j_client.driver.session() as s:
                doc = await (await s.run("MATCH (d:Document {id: $id}) RETURN d.status AS st, d.error AS err", id=doc_id2)).single()
                assert doc["st"] == "DONE"
                
    async with neo4j_client.driver.session() as s:
        await _secure_cleanup(s, "__test__")
