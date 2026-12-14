import logging
import asyncio
from typing import Dict, Any, List
from app.db.neo4j_client import neo4j_client
from app.config import settings

from app.prerequisite.candidate_pairs import build_candidate_pairs
from app.prerequisite.llm_judge import judge_prerequisites
from app.prerequisite.rule_signals import build_course_structural_index, evaluate_rule_signals
from app.prerequisite.fusion import fuse_scores
from app.prerequisite.graph_cleaner import clean_graph_cycles

logger = logging.getLogger(__name__)


async def get_course_chunks_with_mentions(course_id: str) -> List[Dict[str, Any]]:
    """Fetch ordered course chunks with linked MENTIONS concept IDs for Rules v3 structural index."""
    query = """
    MATCH (ch:Chunk {course_id: $course_id})
    OPTIONAL MATCH (ch)-[:MENTIONS]->(c:Concept {course_id: $course_id})
    RETURN ch.id AS chunk_id,
           ch.doc_id AS doc_id,
           ch.index AS chunk_index,
           ch.page AS page,
           ch.heading_path AS heading_path,
           ch.text AS text,
           collect(DISTINCT c.id) AS mentioned_concept_ids
    ORDER BY coalesce(ch.doc_id, ''), coalesce(ch.index, 0), ch.id
    """
    async with neo4j_client.driver.session() as session:
        result = await session.run(query, course_id=course_id)
        return await result.data()

async def get_concept_evidence(course_id: str) -> Dict[str, List[str]]:
    query = """

    MATCH (c:Concept {course_id: $course_id})<-[m:MENTIONS]-(ch:Chunk)

    

    ////sau này làm nhớ xóa  "OR ch.is_evidence = true" sau khi chạy Production moctest bên (tests/test_prerequisite_pipeline.py)



    WHERE m.is_evidence = true OR ch.is_evidence = true
    WITH c, ch.text AS text
    ORDER BY ch.id
    RETURN c.id AS id, collect(text) AS evidence_texts
    """
    async with neo4j_client.driver.session() as session:
        result = await session.run(query, course_id=course_id)
        data = await result.data()
        return {r["id"]: r["evidence_texts"] for r in data}

async def run_prerequisite_pipeline(course_id: str):
    logger.info(f"B\u1eaft \u0111\u1ea7u pipeline ti\u00ean quy\u1ebft cho {course_id}...")
    
    # 1. candidate_pairs
    candidates_dict = await build_candidate_pairs(course_id)
    evidence_dict = await get_concept_evidence(course_id)
    
    # Map \u0111\u1ec3 tra c\u1ee9u target info nhanh
    query = "MATCH (c:Concept {course_id: $course_id}) RETURN c.id AS id, c.name AS name, c.aliases AS aliases"
    async with neo4j_client.driver.session() as session:
        res = await session.run(query, course_id=course_id)
        concept_data = await res.data()
    concept_map = {c["id"]: c for c in concept_data}

    # X\u00e2y d\u1ef1ng ch\u1ec9 m\u1ee5c c\u1ea5u tr\u00fac to\u00e0n kh\u00f3a h\u1ecdc 1 l\u1ea7n duy nh\u1ea5t cho Rules v3
    course_chunks = await get_course_chunks_with_mentions(course_id)
    structural_index = build_course_structural_index(course_chunks, concept_map=concept_map)
    
    all_proposed_edges = []
    
    async def process_target(tgt_id: str, cands: List[Dict[str, Any]]):
        if not cands:
            return []
            
        tgt_obj = concept_map[tgt_id]
        tgt_evidences = evidence_dict.get(tgt_id, [])
        
        # 2. llm_judge
        llm_results = await judge_prerequisites(tgt_obj, cands, tgt_evidences)
        
        # 3. rule_signals (Rules v3: Curriculum-Aware Structural + Bilingual L1-L5 Lexical)
        rule_scores = {}
        for cand in cands:
            score = evaluate_rule_signals(
                tgt_obj["name"],
                cand["name"],
                tgt_evidences,
                target_id=tgt_id,
                candidate_id=cand["id"],
                target_aliases=tgt_obj.get("aliases"),
                candidate_aliases=cand.get("aliases"),
                structural_index=structural_index,
            )
            rule_scores[cand["id"]] = score
            
        # 4. fusion
        edges = fuse_scores(tgt_id, llm_results, rule_scores)
        return edges

    tasks = []
    for tgt_id, cands in candidates_dict.items():
        tasks.append(process_target(tgt_id, cands))
        
    results = await asyncio.gather(*tasks)
    
    for edges in results:
        all_proposed_edges.extend(edges)
        
    # 5. graph_cleaner
    surviving_edges, conflicts, cut_edges = await clean_graph_cycles(course_id, all_proposed_edges)
    
    # 6. Ghi cạnh 
    rescored_ids = list(candidates_dict.keys())
    cut_edge_dicts = [{"source_id": u, "target_id": v} for u, v in cut_edges]
    await save_prerequisite_edges(course_id, surviving_edges, rescored_ids, cut_edge_dicts)
    
    logger.info(f"Ho\u00e0n t\u1ea5t ti\u00ean quy\u1ebft cho {course_id}. \u0110\u1ec1 xu\u1ea5t: {len(all_proposed_edges)}, Ghi l\u1ea1i: {len(surviving_edges)}, Xung \u0111\u1ed9t c\u1ee9ng: {len(conflicts)}")

async def save_prerequisite_edges(course_id: str, edges: List[Dict[str, Any]], rescored_ids: List[str], cut_edges: List[Dict[str, str]]):
    query = """
    // 1. Delete AUTO edges that are no longer selected or were cut
    MATCH (s:Concept {course_id: $course_id})-[r:PREREQUISITE_OF {status: 'AUTO'}]->(t:Concept {course_id: $course_id})
    WHERE (t.id IN $rescored_ids AND NOT any(e IN $edges WHERE e.source_id = s.id AND e.target_id = t.id))
       OR any(ce IN $cut_edges WHERE ce.source_id = s.id AND ce.target_id = t.id)
    DELETE r
    WITH count(r) AS deleted_auto

    // 2. Upsert new edges
    UNWIND $edges AS edge
    MATCH (src:Concept {id: edge.source_id, course_id: $course_id})
    CALL (edge) {
        MATCH (tgt:Concept {id: edge.target_id, course_id: $course_id})
        RETURN tgt
    }
    MERGE (src)-[r:PREREQUISITE_OF]->(tgt)
    ON CREATE SET 
        r.status = 'AUTO',
        r.score = edge.score,
        r.llm_score = coalesce(edge.llm_score, 0),
        r.rule_score = coalesce(edge.rule_score, 0),
        r.source = edge.source,
        r.source_type = edge.source,
        r.evidence = edge.evidence,
        r.evidence_chunk_id = edge.evidence_chunk_id,
        r.model = edge.model,
        r.prompt_version = edge.prompt_version
    ON MATCH SET
        r.score = CASE WHEN r.status = 'AUTO' THEN edge.score ELSE r.score END,
        r.llm_score = CASE WHEN r.status = 'AUTO' THEN coalesce(edge.llm_score, 0) ELSE r.llm_score END,
        r.rule_score = CASE WHEN r.status = 'AUTO' THEN coalesce(edge.rule_score, 0) ELSE r.rule_score END,
        r.source = CASE WHEN r.status = 'AUTO' THEN edge.source ELSE r.source END,
        r.source_type = CASE WHEN r.status = 'AUTO' THEN edge.source ELSE r.source_type END,
        r.evidence = CASE WHEN r.status = 'AUTO' THEN edge.evidence ELSE r.evidence END,
        r.evidence_chunk_id = CASE WHEN r.status = 'AUTO' THEN edge.evidence_chunk_id ELSE r.evidence_chunk_id END,
        r.model = CASE WHEN r.status = 'AUTO' THEN edge.model ELSE r.model END,
        r.prompt_version = CASE WHEN r.status = 'AUTO' THEN edge.prompt_version ELSE r.prompt_version END
        
    WITH count(src) AS updated
    
    // 3. Increment Course version in same transaction
    MATCH (c:Course {id: $course_id})
    SET c.version = coalesce(c.version, 0) + 1
    """
    async with neo4j_client.driver.session() as session:
        await session.run(query, course_id=course_id, edges=edges, rescored_ids=rescored_ids, cut_edges=cut_edges)
