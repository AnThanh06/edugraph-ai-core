import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock, AsyncMock

from app.main import app
client = TestClient(app)

def test_ingest_auth_403():
    response = client.post("/ingest", headers={"X-Internal-Key": "wrong"}, json={"document_id": "1", "course_id": "2", "user_id": "3"})
    assert response.status_code == 403

@patch("app.api.ingest.neo4j_client")
def test_ingest_404_no_document(mock_neo4j):
    # Mock course owner check
    mock_session = AsyncMock()
    mock_neo4j.driver.session.return_value.__aenter__.return_value = mock_session
    
    mock_rec_course = AsyncMock()
    mock_rec_course.single.return_value = {"owner_id": "user1"}
    
    # Mock document check -> not found
    mock_rec_doc = AsyncMock()
    mock_rec_doc.single.return_value = None
    
    mock_session.run.side_effect = [mock_rec_course, mock_rec_doc]
    
    response = client.post("/ingest", headers={"X-Internal-Key": "correct"}, json={"document_id": "doc1", "course_id": "c1", "user_id": "user1"})
    assert response.status_code == 404

@patch("app.api.ingest.neo4j_client")
def test_delete_processing_409(mock_neo4j):
    mock_session = AsyncMock()
    mock_neo4j.driver.session.return_value.__aenter__.return_value = mock_session
    
    mock_rec_course = AsyncMock()
    mock_rec_course.single.return_value = {"owner_id": "user1"}
    
    mock_rec_doc = AsyncMock()
    mock_rec_doc.single.return_value = {"status": "PROCESSING"}
    
    mock_session.run.side_effect = [mock_rec_course, mock_rec_doc]
    
    response = client.delete("/documents/doc-processing?course_id=c1&user_id=user1", headers={"X-Internal-Key": "correct"})
    assert response.status_code == 409

@pytest.mark.asyncio
@patch("app.api.ingest.neo4j_client")
async def test_recover_processing_on_startup(mock_neo4j):
    from app.api.ingest import recover_processing_documents
    mock_session = AsyncMock()
    mock_neo4j.driver.session.return_value.__aenter__.return_value = mock_session
    
    await recover_processing_documents()
    # verify that SET d.status = 'FAILED' query was executed
    assert mock_session.run.call_count == 1
    query_called = mock_session.run.call_args[0][0]
    assert "SET d.status = 'FAILED'" in query_called
    assert "error = 'interrupted by restart'" in query_called

def test_prerequisites_auth_403():
    response = client.post("/courses/c1/prerequisites?user_id=u1", headers={"X-Internal-Key": "wrong"})
    assert response.status_code == 403

@patch("app.api.ingest.neo4j_client")
def test_prerequisites_course_404(mock_neo4j):
    mock_session = AsyncMock()
    mock_neo4j.driver.session.return_value.__aenter__.return_value = mock_session
    mock_rec = AsyncMock()
    mock_rec.single.return_value = None
    mock_session.run.return_value = mock_rec

    response = client.post("/courses/c_none/prerequisites?user_id=u1", headers={"X-Internal-Key": "correct"})
    assert response.status_code == 404

@patch("app.api.ingest.neo4j_client")
def test_prerequisites_owner_403(mock_neo4j):
    mock_session = AsyncMock()
    mock_neo4j.driver.session.return_value.__aenter__.return_value = mock_session
    mock_rec = AsyncMock()
    mock_rec.single.return_value = {"owner_id": "real_owner"}
    mock_session.run.return_value = mock_rec

    response = client.post("/courses/c1/prerequisites?user_id=imposter", headers={"X-Internal-Key": "correct"})
    assert response.status_code == 403
    assert "Permission denied" in response.json()["detail"]

@patch("app.api.ingest.run_prerequisite_pipeline")
@patch("app.api.ingest.neo4j_client")
def test_prerequisites_success_200(mock_neo4j, mock_run_prereq):
    mock_session = AsyncMock()
    mock_neo4j.driver.session.return_value.__aenter__.return_value = mock_session
    mock_rec = AsyncMock()
    mock_rec.single.return_value = {"owner_id": "real_owner"}
    mock_session.run.return_value = mock_rec

    response = client.post("/courses/c1/prerequisites?user_id=real_owner", headers={"X-Internal-Key": "correct"})
    assert response.status_code == 200
    assert response.json()["status"] == "processing prerequisites"



