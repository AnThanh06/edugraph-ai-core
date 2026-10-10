import asyncio
import time
from datetime import datetime, timezone
from typing import Dict, Any, List
from app.db.repo import get_course_concepts, save_ingestion_transaction
from app.core.embedding import embed_model
from app.core.text_utils import normalize_text_unaccent
from app.config import settings
from app.db.neo4j_client import neo4j_client

# Global semaphore: max 1 document at a time
document_semaphore = asyncio.Semaphore(1)
# Locks per course_id
course_locks: Dict[str, asyncio.Lock] = {}

def get_course_lock(course_id: str) -> asyncio.Lock:
    if course_id not in course_locks:
        course_locks[course_id] = asyncio.Lock()
    return course_locks[course_id]

async def update_heartbeat(doc_id: str, progress: str = None):
    query = """
    MATCH (d:Document {id: $doc_id})
    SET d.updated_at = timestamp()
    """
    if progress:
        query = """
        MATCH (d:Document {id: $doc_id})
        SET d.updated_at = timestamp(), d.progress = $progress
        """
    async with neo4j_client.driver.session() as session:
                await session.run(query, doc_id=doc_id, progress=progress)

async def process_document_pipeline(doc_id: str, course_id: str, filename: str):
    t_start = time.perf_counter()
    """
    Thực thi pipeline trích xuất. Chạy hoàn toàn trong RAM, cuối cùng ghi DB 1 lượt.
    """
    async with document_semaphore:
        course_lock = get_course_lock(course_id)
        
        # Lấy file
        from app.ingestion.loaders import load_document
        from app.ingestion.cleaner import clean_text, remove_repeating_headers_footers
        from app.ingestion.chunker import chunk_document
        from app.concept_extraction.candidates import extract_candidates
        from app.concept_extraction.llm_filter import process_chunk_group
        from app.concept_extraction.mention_scanner import scan_mentions
        from app.concept_extraction.merger import merge_concepts
        
        await update_heartbeat(doc_id)
        
        # I/O & Text processing trong to_thread
        def _cpu_bound_text_prep():
            pages = load_document(doc_id, filename)
            cleaned_pages = [(p, clean_text(text)) for p, text in pages]
            cleaned_pages = remove_repeating_headers_footers(cleaned_pages)
            chunks = chunk_document(cleaned_pages, doc_id, course_id)
            
            # Tính unaccent cho fulltext
            for c in chunks:
                c["text_unaccent"] = normalize_text_unaccent(c["text"])
                
            return chunks
            
        t_io = time.perf_counter()
        chunks = await asyncio.to_thread(_cpu_bound_text_prep)
        print(f'[{doc_id}] Load, Clean & Chunk time: {time.perf_counter() - t_io:.2f}s')
        if not chunks:
            print("Tài liệu trống hoặc không hợp lệ.")
            return
            
        await update_heartbeat(doc_id)
        
        # Tính Embedding cho các chunk (chạy 1 lần, dùng cho cả KeyBERT và DB)
        
        chunk_texts = [c["text"] for c in chunks]
        t_embed = time.perf_counter()
        embeddings = await embed_model.embed_batch(chunk_texts)
        print(f'[{doc_id}] Embed chunks time: {time.perf_counter() - t_embed:.2f}s')
        for i, c in enumerate(chunks):
            c["embedding"] = embeddings[i]
            c["embedding_model"] = "BAAI/bge-m3"
            
        await update_heartbeat(doc_id)
        
        # KeyBERT Candidates (to_thread)
        t_cand = time.perf_counter()
        candidates = await asyncio.to_thread(extract_candidates, chunks, embeddings)
        print(f'[{doc_id}] KeyBERT candidates time: {time.perf_counter() - t_cand:.2f}s')
        
        await update_heartbeat(doc_id)
        
        # LLM Filter (asyncio gather)
        # Ghép nhóm chunks (CHUNKS_PER_LLM_CALL)
        total_groups = max(1, len(range(0, len(chunks), settings.CHUNKS_PER_LLM_CALL)))
        completed_groups = 0
        
        async def process_and_report(idx, g_chunks, g_cands):
            nonlocal completed_groups
            res = await process_chunk_group(idx, g_chunks, g_cands)
            completed_groups += 1
            await update_heartbeat(doc_id, progress=f"{completed_groups}/{total_groups}")
            return res
            
        tasks = []
        chunk_groups = []
        for i in range(0, len(chunks), settings.CHUNKS_PER_LLM_CALL):
            group_chunks = chunks[i:i+settings.CHUNKS_PER_LLM_CALL]
            group_cands = candidates[i:i+settings.CHUNKS_PER_LLM_CALL]
            chunk_groups.append(group_chunks)
            tasks.append(process_and_report(i, group_chunks, group_cands))
            
        t_llm = time.perf_counter()
        group_results = await asyncio.gather(*tasks)
        print(f'[{doc_id}] LLM time: {time.perf_counter() - t_llm:.2f}s')
        
        # Gộp kết quả LLM
        new_concepts = []
        total_returned = 0
        total_dropped_no_ev = 0
        total_dropped_fmt = 0
        dropped_concepts = []
        
        for concepts, stats in group_results:
            new_concepts.extend(concepts)
            total_returned += stats["total_returned"]
            total_dropped_no_ev += stats["dropped_no_evidence"]
            total_dropped_fmt += stats["dropped_format"]
            dropped_concepts.extend(stats.get("dropped_list", []))
            
            print(f"[{doc_id}] LLM returned: {total_returned} | Dropped (no evidence): {total_dropped_no_ev} | Dropped (format): {total_dropped_fmt}")
        
        await update_heartbeat(doc_id)
        
        # Locking khi đụng đến DB
        async with course_lock:
            # Lấy concept hiện tại của course
            db_concepts = await get_course_concepts(course_id)
            
            # Gộp và xử lý
            t_merge = time.perf_counter()
            merged_new, merge_cands = await asyncio.to_thread(merge_concepts, new_concepts, db_concepts)
            print(f'[{doc_id}] Merge logic time: {time.perf_counter() - t_merge:.2f}s')
            
            # Tính order và embedding cho các concept mới
            concept_texts_to_embed = []
            for nc in merged_new:
                # Tính order
                fc_index = nc.get("first_chunk_index", 0)
                # Dùng seq mặc định 1 vì Python không trực tiếp quản lý seq, Java gửi nếu cần. 
                # Tạm gán: seq = 1
                seq = 1
                nc["order"] = seq * 100000 + fc_index
                
                # Tạo chuỗi embed: name; alias1; alias2
                aliases = nc.get("aliases", [])[:settings.CONCEPT_EMBED_MAX_ALIASES]
                emb_str = nc["canonical"]
                if aliases:
                    emb_str += "; " + "; ".join(aliases)
                concept_texts_to_embed.append(emb_str)
                
            if concept_texts_to_embed:
                c_embs = await embed_model.embed_batch(concept_texts_to_embed)
                for i, nc in enumerate(merged_new):
                    nc["embedding"] = c_embs[i]
                    nc["embedding_model"] = "BAAI/bge-m3"
                    
            # Sinh Mentions: từ LLM và từ Scanner
            mentions = []
            
            # MENTIONS (a): từ LLM
            # Duyệt danh sách new_concepts ban đầu (kể cả những cái bị gộp)
            for nc in new_concepts:
                # Nếu bị gộp, nó sẽ có merge_target_id, nhưng ta map ngược bằng key
                concept_key = nc.get("key") 
                # Chờ chút, trong merger.py, nc["key"] = normalize_concept_key
                mentions.append({
                    "chunk_id": nc["evidence_chunk_id"],
                    "concept_key": nc.get("key"), 
                    "is_evidence": True,
                    "start": nc["evidence_start"],
                    "end": nc["evidence_end"]
                })
                
                        # MENTIONS (b)
            all_concepts = db_concepts + merged_new
            final_mentions = {}
            scanned_mentions = await asyncio.to_thread(scan_mentions, chunks, all_concepts)
            for m in scanned_mentions:
                pair = (m['chunk_id'], m['concept_key'])
                final_mentions[pair] = m
            for m in mentions:
                pair = (m['chunk_id'], m['concept_key'])
                if pair in final_mentions:
                    final_mentions[pair]['is_evidence'] = True
                    final_mentions[pair]['start'] = m['start']
                    final_mentions[pair]['end'] = m['end']
                else:
                    m['count'] = 1
                    final_mentions[pair] = m
            mentions = list(final_mentions.values())

            
            await update_heartbeat(doc_id)

            # Cuối cùng, Ghi 1 transaction
            print(f"[{doc_id}] Saving transaction: {len(chunks)} chunks, {len(merged_new)} new concepts, {len(mentions)} mentions.")
            t_save = time.perf_counter()
            for c in merged_new:
                if "canonical" in c:
                    c["name"] = c["canonical"]
            record = await save_ingestion_transaction(
                doc_id=doc_id,
                course_id=course_id,
                chunks=chunks,
                concepts=merged_new,
                mentions=mentions
            )

            print(f"[{doc_id}] Save DB time: {time.perf_counter() - t_save:.2f}s")
            if record:
                print(f"[{doc_id}] Saved: {len(chunks)} chunks, {len(merged_new)} concepts, {len(mentions)} mentions. Version: {record['version']}")
                print(f"[{doc_id}] Deleted orphans: {record.get("deleted_orphans", 0)}")

            return {
                "valid_concepts": merged_new,
                "dropped_concepts": dropped_concepts,
                "merge_candidates": merge_cands,
                "stats": {
                    "dropped_evidence": total_dropped_no_ev,
                    "total_returned": total_returned
                }
            }
