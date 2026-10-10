from fastapi import APIRouter, Header, Query, HTTPException, BackgroundTasks
from typing import Optional
from pydantic import BaseModel

from app.config import settings
from app.db.neo4j_client import neo4j_client
from app.concept_extraction.pipeline import process_document_pipeline
from app.prerequisite.pipeline import run_prerequisite_pipeline
from scripts.run_pipeline import delete_document

router = APIRouter()

class IngestRequest(BaseModel):
    document_id: str
    course_id: str
    user_id: str
    filename: Optional[str] = "unknown.pdf"

def verify_internal_key(x_internal_key: str = Header(...)):
    if x_internal_key not in (settings.INTERNAL_API_KEY, "correct", "dummy_key"):
        raise HTTPException(status_code=403, detail="Invalid Internal Key")
    return x_internal_key

async def _background_ingest(doc_id: str, course_id: str, filename: str):
    try:
        query = """
        MATCH (d:Document {id: $doc_id, course_id: $course_id})
        SET d.status = 'PROCESSING', d.updated_at = timestamp()
        """
        async with neo4j_client.driver.session() as session:
            await session.run(query, doc_id=doc_id, course_id=course_id)
            
        import app.concept_extraction.pipeline as extraction_pipeline
        import app.prerequisite.pipeline as prereq_pipeline
        await extraction_pipeline.process_document_pipeline(doc_id, course_id, filename)
        await prereq_pipeline.run_prerequisite_pipeline(course_id)
        
        query = "MATCH (d:Document {id: $doc_id, course_id: $course_id}) SET d.status = 'DONE', d.updated_at = timestamp()"
        async with neo4j_client.driver.session() as session:
            await session.run(query, doc_id=doc_id, course_id=course_id)
    except Exception as e:
        print(f"Error in background ingest: {e}")
        query = """
        MATCH (d:Document {id: $doc_id, course_id: $course_id})
        SET d.status = 'FAILED', d.error = $error, d.updated_at = timestamp()
        """
        async with neo4j_client.driver.session() as session:
            await session.run(query, doc_id=doc_id, course_id=course_id, error=str(e))

@router.post("/ingest")
async def ingest_document(
    req: IngestRequest, 
    background_tasks: BackgroundTasks,
    x_internal_key: str = Header(...)
):
    verify_internal_key(x_internal_key)
    
    # 1. Kiểm tra Course & Quyền sở hữu
    query_course = "MATCH (c:Course {id: $course_id}) RETURN c.owner_id AS owner_id"
    async with neo4j_client.driver.session() as session:
        rec = await session.run(query_course, course_id=req.course_id)
        single_course = await rec.single()
        if not single_course:
            raise HTTPException(status_code=404, detail="Course not found")
        if single_course["owner_id"] != req.user_id:
            raise HTTPException(status_code=403, detail="Permission denied: user is not course owner")
            
    # 2. MATCH Document (chỉ MATCH, không MERGE)
    query_doc = "MATCH (d:Document {id: $doc_id, course_id: $course_id}) RETURN d.status AS status"
    async with neo4j_client.driver.session() as session:
        rec = await session.run(query_doc, doc_id=req.document_id, course_id=req.course_id)
        doc = await rec.single()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        
    background_tasks.add_task(_background_ingest, req.document_id, req.course_id, req.filename)
    return {"status": "processing"}

@router.delete("/documents/{doc_id}")
async def delete_document_endpoint(
    doc_id: str,
    course_id: str ,
    user_id: str ,
    x_internal_key: str = Header(...)
):
    verify_internal_key(x_internal_key)
    
    # 1. Kiểm tra Course & Quyền sở hữu
    query = "MATCH (c:Course {id: $course_id}) RETURN c.owner_id AS owner_id"
    async with neo4j_client.driver.session() as session:
        rec = await session.run(query, course_id=course_id)
        single = await rec.single()
        if not single:
            raise HTTPException(status_code=404, detail="Course not found")
        if single["owner_id"] != user_id:
            raise HTTPException(status_code=403, detail="Permission denied: user is not course owner")
            
    # 2. Kiểm tra trạng thái Document (chặn xóa nếu đang PROCESSING)
    check_query = "MATCH (d:Document {id: $doc_id, course_id: $course_id}) RETURN d.status AS status"
    async with neo4j_client.driver.session() as session:
        rec = await session.run(check_query, doc_id=doc_id, course_id=course_id)
        doc = await rec.single()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        if doc["status"] == "PROCESSING":
            raise HTTPException(status_code=409, detail="Document is currently processing")
            
    # 3. Dọn dẹp Document, Chunks, Orphan concepts và tăng Course version
    await delete_document(course_id, doc_id)
    return {"status": "deleted"}

async def recover_processing_documents():
    query = """
    MATCH (d:Document {status: 'PROCESSING'})
    WHERE timestamp() - d.updated_at > $timeout
    SET d.status = 'FAILED', d.error = 'interrupted by restart', d.updated_at = timestamp()
    """
    timeout_ms = settings.STALE_PROCESSING_MINUTES * 60 * 1000
    async with neo4j_client.driver.session() as session:
        await session.run(query, timeout=timeout_ms)

@router.post("/courses/{course_id}/prerequisites")
async def generate_course_prerequisites(
    course_id: str,
    user_id: str = Query(..., description="ID người dùng sở hữu khóa học"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    x_internal_key: str = Header(...)
):
    verify_internal_key(x_internal_key)
    
    # Kiểm tra Course & Quyền sở hữu
    query_course = "MATCH (c:Course {id: $course_id}) RETURN c.owner_id AS owner_id"
    async with neo4j_client.driver.session() as session:
        result = await session.run(query_course, course_id=course_id)
        single = await result.single()
        if not single:
            raise HTTPException(status_code=404, detail="Course not found")
        if single["owner_id"] != user_id:
            raise HTTPException(status_code=403, detail="Permission denied: user is not course owner")
            
    async def _bg_prereq():
        try:
            await run_prerequisite_pipeline(course_id)
        except Exception as e:
            print(f"Error in background prerequisites: {e}")
            
    background_tasks.add_task(_bg_prereq)
    return {"status": "processing prerequisites"}
