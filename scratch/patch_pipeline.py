import re
with open('app/concept_extraction/pipeline.py', 'r', encoding='utf-8') as f: text = f.read()
patch = '''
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
'''
text = re.sub(r'        tasks = \[\]\s*chunk_groups = \[\]\s*for i in range\(0, len\(chunks\), settings\.CHUNKS_PER_LLM_CALL\):.*?tasks\.append\(process_chunk_group\(i, group_chunks, group_cands\)\)', patch.strip(), text, flags=re.DOTALL)
with open('app/concept_extraction/pipeline.py', 'w', encoding='utf-8') as f: f.write(text)
