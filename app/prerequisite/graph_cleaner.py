import networkx as nx
import logging
from typing import List, Dict, Any, Tuple
from app.db.neo4j_client import neo4j_client

logger = logging.getLogger(__name__)

async def clean_graph_cycles(course_id: str, proposed_edges: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[List[str]]]:
    """
    Nạp đồ thị từ Neo4j (bao gồm CONFIRMED, MANUAL, AUTO) cộng với các cạnh đề xuất (proposed_edges).
    Tìm và cắt chu trình bằng NetworkX.
    Trả về danh sách proposed_edges còn lại sau khi loại bỏ các cạnh gây vòng lặp, danh sách xung đột cứng và danh sách cạnh bị cắt.
    """
    # 1. Lấy các cạnh hiện có từ Neo4j
    query = """
    MATCH (src:Concept {course_id: $course_id})-[r:PREREQUISITE_OF]->(tgt:Concept {course_id: $course_id})
    WHERE r.status IN ['CONFIRMED', 'MANUAL', 'AUTO']
    RETURN src.id AS src_id, tgt.id AS tgt_id, r.status AS status, coalesce(r.score, 1.0) AS score
    ORDER BY src.id, tgt.id
    """
    async with neo4j_client.driver.session() as session:
        result = await session.run(query, course_id=course_id)
        db_edges = await result.data()
        
    G = nx.DiGraph()
    
    # 2. Nạp các cạnh hiện có trong DB vào đồ thị
    for e in db_edges:
        if e['src_id'] != e['tgt_id']: # Bỏ cạnh tự khép (self-loop)
            # Chú ý: ép kiểu score sang float
            G.add_edge(e['src_id'], e['tgt_id'], status=e['status'], score=float(e['score']), is_proposed=False)
            
    # 3. Nạp các cạnh đề xuất vào đồ thị (cạnh đề xuất luôn có trạng thái AUTO)
    proposed_map = {}
    for pe in proposed_edges:
        src = pe['source_id']
        tgt = pe['target_id']
        score = pe['score']
        
        if src == tgt: continue
        
        # Nếu cạnh đã có sẵn trong DB (CONFIRMED/MANUAL), không được ghi đè
        # nên không thêm vào G dưới dạng proposed (vì đây là cạnh cứng trong DB).
        # Nếu là cạnh AUTO từ DB thì cập nhật lại điểm score.
        if G.has_edge(src, tgt):
            st = G[src][tgt]['status']
            if st in ['CONFIRMED', 'MANUAL']:
                continue # Giữ nguyên cạnh cứng từ DB
            else:
                # Cập nhật tạm thời điểm số của cạnh AUTO
                G[src][tgt]['score'] = score
                G[src][tgt]['is_proposed'] = True
                proposed_map[(src, tgt)] = pe
        else:
            G.add_edge(src, tgt, status='AUTO', score=score, is_proposed=True)
            proposed_map[(src, tgt)] = pe
            
    # 4. Tìm và cắt chu trình
    conflicts = []
    cut_edges = []
    
    # Đồ thị NetworkX duy trì thứ tự chèn đỉnh/cạnh (Python 3.7+)
    
    while True:
        try:
            # find_cycle trả về 1 chu trình nếu còn tồn tại
            cycle = nx.find_cycle(G)
        except nx.NetworkXNoCycle:
            break
            
        # cycle trả về từ NetworkX có dạng: [(u, v), (v, w), ...]
        edges_in_cycle = [(u, v, G[u][v]) for u, v in cycle]
        
        # Tìm cạnh AUTO yếu nhất để cắt
        # Ưu tiên cắt cạnh AUTO; nếu chu trình toàn cạnh cứng thì ghi nhận xung đột và tạm gỡ 1 cạnh trên RAM
        auto_edges = [(u, v, data) for u, v, data in edges_in_cycle if data['status'] == 'AUTO']
        
        if not auto_edges:
            # Chu trình chỉ gồm cạnh CONFIRMED / MANUAL => Xung đột cứng
            logger.warning(f"Hard cycle detected: {cycle}")
            conflicts.append([f"{u}->{v}" for u, v in cycle])
            # Để tránh lặp vô hạn ở nx.find_cycle, tạm gỡ 1 cạnh khỏi G (chỉ trên RAM, không xóa khỏi DB)
            u_remove, v_remove = cycle[0]
            G.remove_edge(u_remove, v_remove)
            continue
            
        # Tìm cạnh AUTO có score thấp nhất; nếu bằng nhau thì phá hòa theo chênh lệch bậc tô-pô (net_diff), rồi đến (u, v)
        def edge_sort_key(item):
            u, v, data = item
            net_diff = (G.out_degree(u) - G.in_degree(u)) - (G.out_degree(v) - G.in_degree(v))
            return (data['score'], net_diff, u, v)
            
        auto_edges.sort(key=edge_sort_key)
        weakest_u, weakest_v, weakest_data = auto_edges[0]
        
        logger.info(f"Cutting edge to break cycle: {weakest_u} -> {weakest_v} (score: {weakest_data['score']})")
        cut_edges.append((weakest_u, weakest_v))
        G.remove_edge(weakest_u, weakest_v)
        
        # Nếu cạnh bị cắt là cạnh đề xuất thì xóa khỏi proposed_map
        if weakest_data.get('is_proposed', False):
            if (weakest_u, weakest_v) in proposed_map:
                del proposed_map[(weakest_u, weakest_v)]
                
    # Trả về các cạnh đề xuất còn sót lại, danh sách xung đột cứng và các cạnh đã cắt
    surviving_proposed = list(proposed_map.values())
    return surviving_proposed, conflicts, cut_edges
