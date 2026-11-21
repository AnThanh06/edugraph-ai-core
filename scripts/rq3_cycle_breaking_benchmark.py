#!/usr/bin/env python3
"""
RQ3 Benchmark: Cycle Breaking & DAG Enforcement on Fixed G_raw (EduGraph-AI).

Evaluates the 4 cycle-breaking methods on fixed G_raw (benchmark_outputs/rq2b/g_raw_edges.json):
  1. Random Cycle Cut (mean ± SD, [5%–95%], 1,000 seeds)
  2. Unweighted Heuristic (DFS Back-Edge)
  3. Weighted Min-S_llm Cut (Điểm LLM thuần trên G_raw)
  4. Weighted Min-S_hybrid Cut (Ours — matching app/prerequisite/graph_cleaner.py)

Outputs ONLY the 6 table fields requested:
  - method
  - e_cut
  - labeled_cut
  - gold_pos_lost
  - p_cut
  - pvr (PVR_path / PVR_graph)
"""

from __future__ import annotations

import csv
import heapq
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.retrieval.path_engine import validate_path
from scripts.rq2b_evaluate import (
    LABELED_EDGES_PATH,
    build_gold_edge_sets,
    load_ml_labeled_file,
)
from scripts.rq2b_utils import (
    RQ2B_OUT_DIR,
    compute_file_sha256,
    get_git_commit,
    get_git_dirty_status,
    load_core_concepts_only,
)

RQ3_OUT_DIR = os.path.join("benchmark_outputs", "rq3")
G_RAW_PATH = os.path.join(RQ2B_OUT_DIR, "g_raw_edges.json")
ORACLE_STF_PATH = os.path.join(RQ2B_OUT_DIR, "oracle_nodes_stanford.json")
ORACLE_WASH_PATH = os.path.join(RQ2B_OUT_DIR, "oracle_nodes_washington.json")

NUM_RANDOM_CUT_SEEDS = 1000
NUM_PATH_RANDOM_SEEDS = 100
WILSON_Z = 1.96
BASE_SEED = 20260301


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def wilson_ci(successes: int, n: int, z: float = WILSON_Z) -> Tuple[float, float]:
    """95% Wilson score confidence interval (z = 1.96) returned as proportions in [0, 1]."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def summarize_samples(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    p05, p95 = np.percentile(arr, [5.0, 95.0])
    return {
        "mean": float(np.mean(arr)),
        "sd": sd,
        "p05": float(p05),
        "p95": float(p95),
    }


# ---------------------------------------------------------------------------
# Cycle-Breaking Algorithms (Strict Zero Label Leakage)
# ---------------------------------------------------------------------------

def cycle_break_find_cycle_fast(
    node_order: Sequence[str],
    adj_lists: Dict[str, List[str]],
    edge_chooser: Callable[[List[Tuple[str, str]]], Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """
    Exact repeated nx.find_cycle(G) accelerated by skipping permanently-acyclic subtrees.
    """
    n = len(node_order)
    idx_of = {nid: i for i, nid in enumerate(node_order)}
    adj: List[List[int]] = [
        [idx_of[v] for v in adj_lists.get(u, ())]
        for u in node_order
    ]

    permanently_acyclic = [False] * n
    cut_edges: List[Tuple[str, str]] = []

    while True:
        color = [0] * n
        parent = [-1] * n
        found_cycle: Optional[List[Tuple[int, int]]] = None

        for start in range(n):
            if permanently_acyclic[start] or color[start] != 0:
                continue
            stack: List[Tuple[int, int]] = [(start, 0)]
            color[start] = 1
            while stack:
                u, ptr = stack[-1]
                nbrs = adj[u]
                if ptr < len(nbrs):
                    stack[-1] = (u, ptr + 1)
                    v = nbrs[ptr]
                    if permanently_acyclic[v]:
                        continue
                    cv = color[v]
                    if cv == 0:
                        color[v] = 1
                        parent[v] = u
                        stack.append((v, 0))
                    elif cv == 1:
                        cyc_nodes = [u]
                        cur = u
                        while cur != v:
                            cur = parent[cur]
                            cyc_nodes.append(cur)
                        cyc_nodes.reverse()
                        found_cycle = [
                            (cyc_nodes[i], cyc_nodes[(i + 1) % len(cyc_nodes)])
                            for i in range(len(cyc_nodes))
                        ]
                        break
                else:
                    color[u] = 2
                    permanently_acyclic[u] = True
                    stack.pop()
            if found_cycle is not None:
                break

        if found_cycle is None:
            break

        cycle_str = [(node_order[u], node_order[v]) for u, v in found_cycle]
        cu_str, cv_str = edge_chooser(cycle_str)
        cu, cv = idx_of[cu_str], idx_of[cv_str]
        adj[cu].remove(cv)
        cut_edges.append((cu_str, cv_str))

    return cut_edges


def cycle_break_dfs_backedge(
    node_order: Sequence[str],
    adj_lists: Dict[str, List[str]],
) -> List[Tuple[str, str]]:
    """Method 2: Unweighted Heuristic (DFS Back-Edge)."""
    color: Dict[str, int] = {nid: 0 for nid in node_order}
    cut_edges: List[Tuple[str, str]] = []

    for start in node_order:
        if color[start] != 0:
            continue
        stack: List[Tuple[str, int]] = [(start, 0)]
        color[start] = 1
        while stack:
            u, ptr = stack[-1]
            nbrs = adj_lists.get(u, [])
            if ptr < len(nbrs):
                stack[-1] = (u, ptr + 1)
                v = nbrs[ptr]
                cv = color[v]
                if cv == 0:
                    color[v] = 1
                    stack.append((v, 0))
                elif cv == 1:
                    cut_edges.append((u, v))
            else:
                color[u] = 2
                stack.pop()

    return cut_edges


def _tarjan_scc_subset(
    sub_nodes: Sequence[int],
    adj: List[Set[int]],
    allowed: Set[int],
) -> List[List[int]]:
    index_counter = 0
    indices: Dict[int, int] = {}
    lowlink: Dict[int, int] = {}
    on_stack: Set[int] = set()
    tarjan_stack: List[int] = []
    sccs: List[List[int]] = []

    for root in sub_nodes:
        if root in indices:
            continue
        indices[root] = lowlink[root] = index_counter
        index_counter += 1
        tarjan_stack.append(root)
        on_stack.add(root)
        root_nbrs = [w for w in adj[root] if w in allowed]
        call_stack: List[Tuple[int, List[int], int]] = [(root, root_nbrs, 0)]

        while call_stack:
            v, nbrs, ptr = call_stack[-1]
            if ptr < len(nbrs):
                call_stack[-1] = (v, nbrs, ptr + 1)
                w = nbrs[ptr]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    w_nbrs = [x for x in adj[w] if x in allowed]
                    call_stack.append((w, w_nbrs, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent_v = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent_v]:
                        lowlink[parent_v] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: List[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)

    return sccs


def cycle_break_min_s_llm_pure(
    node_ids: Sequence[str],
    edges_with_weights: Sequence[Tuple[str, str, float]],
) -> List[Tuple[str, str]]:
    """
    Method 3: Weighted Min-S_llm Cut (Điểm LLM thuần trên G_raw).
    Iteratively cuts the lowest-S_llm edge inside non-trivial SCCs until the graph is a DAG.
    """
    sorted_nodes = sorted(node_ids)
    n = len(sorted_nodes)
    idx_of = {nid: i for i, nid in enumerate(sorted_nodes)}

    adj: List[Set[int]] = [set() for _ in range(n)]
    edge_weight: Dict[Tuple[int, int], float] = {}
    for u_s, v_s, w in edges_with_weights:
        u, v = idx_of[u_s], idx_of[v_s]
        adj[u].add(v)
        edge_weight[(u, v)] = float(w)

    init_sccs = _tarjan_scc_subset(list(range(n)), adj, set(range(n)))
    node_to_scc: Dict[int, int] = {}
    scc_members: Dict[int, Set[int]] = {}
    next_scc_id = 0
    for comp in init_sccs:
        if len(comp) > 1:
            cid = next_scc_id
            next_scc_id += 1
            cset = set(comp)
            scc_members[cid] = cset
            for x in comp:
                node_to_scc[x] = cid

    heap: List[Tuple[float, Tuple[str, str], int, int]] = []
    for (u, v), w in edge_weight.items():
        su = node_to_scc.get(u, -1)
        if su != -1 and su == node_to_scc.get(v, -2):
            heapq.heappush(heap, (w, (sorted_nodes[u], sorted_nodes[v]), u, v))

    cut_edges: List[Tuple[str, str]] = []
    while heap:
        w, tk, u, v = heapq.heappop(heap)
        su = node_to_scc.get(u, -1)
        if su == -1 or su != node_to_scc.get(v, -2) or v not in adj[u]:
            continue
        adj[u].remove(v)
        cut_edges.append((sorted_nodes[u], sorted_nodes[v]))

        comp_nodes = scc_members[su]
        sub_sccs = _tarjan_scc_subset(list(comp_nodes), adj, comp_nodes)
        if len(sub_sccs) == 1 and len(sub_sccs[0]) == len(comp_nodes):
            continue
        del scc_members[su]
        for x in comp_nodes:
            del node_to_scc[x]
        for piece in sub_sccs:
            if len(piece) > 1:
                new_cid = next_scc_id
                next_scc_id += 1
                pset = set(piece)
                scc_members[new_cid] = pset
                for x in piece:
                    node_to_scc[x] = new_cid

    return cut_edges


def cycle_break_min_s_hybrid_ours(
    node_ids: Sequence[str],
    edges_with_weights: Sequence[Tuple[str, str, float]],
) -> List[Tuple[str, str]]:
    """
    Method 4: Weighted Min-S_hybrid Cut (Ours) — exact replication of app/prerequisite/graph_cleaner.py:
      Repeatedly finds a cycle via nx.find_cycle(G) and removes the weakest edge by
      (score_hybrid, (out_deg(u) - in_deg(u)) - (out_deg(v) - in_deg(v)), u, v).
    """
    G = nx.DiGraph()
    for nid in sorted(node_ids):
        G.add_node(nid)
    for u, v, w in sorted(edges_with_weights, key=lambda x: (x[0], x[1])):
        G.add_edge(u, v, score=float(w))

    cut_edges: List[Tuple[str, str]] = []
    while True:
        try:
            cyc = nx.find_cycle(G)
        except nx.NetworkXNoCycle:
            break
        u_c, v_c = min(
            cyc,
            key=lambda e: (
                G[e[0]][e[1]]["score"],
                (G.out_degree(e[0]) - G.in_degree(e[0])) - (G.out_degree(e[1]) - G.in_degree(e[1])),
                (e[0], e[1]),
            ),
        )
        cut_edges.append((u_c, v_c))
        G.remove_edge(u_c, v_c)

    assert nx.is_directed_acyclic_graph(G)
    return cut_edges


# ---------------------------------------------------------------------------
# DAG Evaluation Helpers
# ---------------------------------------------------------------------------

def compute_dag_pvr_graph(
    node_ids: Sequence[str],
    dag_edges: Sequence[Tuple[str, str]],
    e_gold_pos_idx: Sequence[Tuple[int, int]],
    idx_of: Dict[str, int],
) -> Tuple[float, nx.DiGraph]:
    n = len(node_ids)
    G_dag = nx.DiGraph()
    G_dag.add_nodes_from(node_ids)
    G_dag.add_edges_from(dag_edges)

    topo_str = list(nx.topological_sort(G_dag))
    adj_idx: List[List[int]] = [[] for _ in range(n)]
    for u, v in dag_edges:
        adj_idx[idx_of[u]].append(idx_of[v])

    reach = [0] * n
    for u_str in reversed(topo_str):
        u = idx_of[u_str]
        m = 1 << u
        for v in adj_idx[u]:
            m |= reach[v]
        reach[u] = m

    pvr_viol = sum(1 for a_i, b_i in e_gold_pos_idx if (reach[b_i] >> a_i) & 1)
    pvr_graph = pvr_viol / len(e_gold_pos_idx) if e_gold_pos_idx else 0.0
    return pvr_graph, G_dag


def compute_pvr_path_single(
    G_dag: nx.DiGraph,
    rng: random.Random,
    e_gold_pos: Set[Tuple[str, str]],
) -> float:
    rand_key = {nid: rng.random() for nid in G_dag.nodes()}
    linear_order = list(nx.lexicographical_topological_sort(G_dag, key=lambda c: rand_key[c]))
    assert validate_path(G_dag, linear_order) == 0
    pos = {nid: idx for idx, nid in enumerate(linear_order)}
    viol = sum(1 for a, b in e_gold_pos if pos[a] > pos[b])
    return viol / len(e_gold_pos) if e_gold_pos else 0.0


def compute_pvr_path_mean(
    G_dag: nx.DiGraph,
    e_gold_pos: Set[Tuple[str, str]],
    seed_offset: int,
) -> float:
    rates: List[float] = []
    for s in range(NUM_PATH_RANDOM_SEEDS):
        rng = random.Random(BASE_SEED + 700000 + seed_offset * 1000 + s)
        rates.append(compute_pvr_path_single(G_dag, rng, e_gold_pos))
    return float(np.mean(rates))


def evaluate_deterministic_method(
    method_label: str,
    node_ids: Sequence[str],
    all_edges: Sequence[Tuple[str, str]],
    cut_edges: Sequence[Tuple[str, str]],
    e_gold_pos: Set[Tuple[str, str]],
    e_gold_pos_idx: Sequence[Tuple[int, int]],
    idx_of: Dict[str, int],
    e_labeled: Set[Tuple[str, str]],
    path_seed_offset: int,
) -> Dict[str, Any]:
    cut_set = set(cut_edges)
    dag_edges = [e for e in all_edges if e not in cut_set]
    pvr_graph, G_dag = compute_dag_pvr_graph(node_ids, dag_edges, e_gold_pos_idx, idx_of)
    assert nx.is_directed_acyclic_graph(G_dag)
    pvr_path = compute_pvr_path_mean(G_dag, e_gold_pos, seed_offset=path_seed_offset)

    e_cut = len(cut_edges)
    labeled_cuts = [e for e in cut_edges if e in e_labeled]
    labeled_n = len(labeled_cuts)
    labeled_pct = (labeled_n / e_cut * 100.0) if e_cut else 0.0
    gold_lost = sum(1 for e in labeled_cuts if e in e_gold_pos)
    true_cut = labeled_n - gold_lost
    p_cut = (true_cut / labeled_n * 100.0) if labeled_n else 0.0
    ci_lo, ci_hi = wilson_ci(true_cut, labeled_n)

    return {
        "method": method_label,
        "e_cut": f"{e_cut:,}",
        "labeled_cut": f"{labeled_n:,} ({labeled_pct:.1f}%)",
        "gold_pos_lost": f"{gold_lost:,}",
        "p_cut": f"{p_cut:.2f}% [{ci_lo*100:.2f}%–{ci_hi*100:.2f}%]",
        "pvr": f"{pvr_path*100:.2f}% / {pvr_graph*100:.2f}%",
        "raw": {
            "e_cut": e_cut,
            "labeled_cut_n": labeled_n,
            "labeled_cut_pct": round(labeled_pct, 2),
            "gold_pos_lost": gold_lost,
            "p_cut_pct": round(p_cut, 2),
            "p_cut_wilson_ci95_pct": [round(ci_lo * 100, 2), round(ci_hi * 100, 2)],
            "pvr_path_pct": round(pvr_path * 100, 2),
            "pvr_graph_pct": round(pvr_graph * 100, 2),
        },
    }


def run_scope(
    scope_name: str,
    node_ids: Sequence[str],
    raw_edge_dicts: Sequence[Dict[str, Any]],
    e_gold_pos: Set[Tuple[str, str]],
    e_labeled: Set[Tuple[str, str]],
    scope_idx: int,
) -> List[Dict[str, Any]]:
    sorted_nodes = sorted(node_ids)
    idx_of = {nid: i for i, nid in enumerate(sorted_nodes)}
    e_gold_pos_idx = [(idx_of[a], idx_of[b]) for (a, b) in e_gold_pos]

    edge_dicts_sorted = sorted(raw_edge_dicts, key=lambda e: (e["source_id"], e["target_id"]))
    all_edges = [(e["source_id"], e["target_id"]) for e in edge_dicts_sorted]
    edges_llm = [(e["source_id"], e["target_id"], float(e["score_llm"])) for e in edge_dicts_sorted]
    edges_hyb = [(e["source_id"], e["target_id"], float(e["score_hybrid"])) for e in edge_dicts_sorted]

    canon_adj: Dict[str, List[str]] = {nid: [] for nid in sorted_nodes}
    for u, v in all_edges:
        canon_adj[u].append(v)

    seed_base_offset = scope_idx + 1

    # --- 1. Random Cycle Cut (1,000 seeds) ---
    e_cut_list: List[float] = []
    lbl_n_list: List[float] = []
    lbl_pct_list: List[float] = []
    gold_lost_list: List[float] = []
    p_cut_list: List[float] = []
    pvr_g_list: List[float] = []
    pvr_p_list: List[float] = []

    for s in range(NUM_RANDOM_CUT_SEEDS):
        rng = random.Random(BASE_SEED + seed_base_offset * 100000 + s)
        perm_nodes = list(sorted_nodes)
        rng.shuffle(perm_nodes)
        perm_adj: Dict[str, List[str]] = {}
        for u in perm_nodes:
            nbrs = list(canon_adj[u])
            rng.shuffle(nbrs)
            perm_adj[u] = nbrs

        cut_s = cycle_break_find_cycle_fast(
            perm_nodes, perm_adj, lambda cyc, _rng=rng: _rng.choice(cyc)
        )
        cut_set = set(cut_s)
        dag_edges = [e for e in all_edges if e not in cut_set]
        pvr_g, G_dag = compute_dag_pvr_graph(sorted_nodes, dag_edges, e_gold_pos_idx, idx_of)
        rng_path = random.Random(BASE_SEED + seed_base_offset * 100000 + 50000 + s)
        pvr_p = compute_pvr_path_single(G_dag, rng_path, e_gold_pos)

        ec = len(cut_s)
        ln = sum(1 for e in cut_s if e in e_labeled)
        gl = sum(1 for e in cut_s if e in e_gold_pos)
        tc = ln - gl
        pc = (tc / ln * 100.0) if ln else 0.0

        e_cut_list.append(float(ec))
        lbl_n_list.append(float(ln))
        lbl_pct_list.append((ln / ec * 100.0) if ec else 0.0)
        gold_lost_list.append(float(gl))
        p_cut_list.append(pc)
        pvr_g_list.append(pvr_g * 100.0)
        pvr_p_list.append(pvr_p * 100.0)

    s_ec = summarize_samples(e_cut_list)
    s_ln = summarize_samples(lbl_n_list)
    s_lp = summarize_samples(lbl_pct_list)
    s_gl = summarize_samples(gold_lost_list)
    s_pc = summarize_samples(p_cut_list)
    s_pg = summarize_samples(pvr_g_list)
    s_pp = summarize_samples(pvr_p_list)

    row1 = {
        "method": "1. Random Cycle Cut (mean ± SD, [5%–95%], 1,000 seeds)",
        "e_cut": f"{s_ec['mean']:,.1f} ± {s_ec['sd']:.1f}",
        "labeled_cut": f"{s_ln['mean']:,.1f} ({s_lp['mean']:.1f}%)",
        "gold_pos_lost": f"{s_gl['mean']:,.1f} ± {s_gl['sd']:.1f}",
        "p_cut": f"{s_pc['mean']:.2f} ± {s_pc['sd']:.2f}% [{s_pc['p05']:.1f}%–{s_pc['p95']:.1f}%]",
        "pvr": f"{s_pp['mean']:.2f}% / {s_pg['mean']:.2f}%",
        "raw": {
            "e_cut_mean": round(s_ec["mean"], 1),
            "e_cut_sd": round(s_ec["sd"], 1),
            "labeled_cut_n_mean": round(s_ln["mean"], 1),
            "labeled_cut_pct_mean": round(s_lp["mean"], 1),
            "gold_pos_lost_mean": round(s_gl["mean"], 1),
            "gold_pos_lost_sd": round(s_gl["sd"], 1),
            "p_cut_mean_pct": round(s_pc["mean"], 2),
            "p_cut_sd_pct": round(s_pc["sd"], 2),
            "p_cut_p05_p95_pct": [round(s_pc["p05"], 1), round(s_pc["p95"], 1)],
            "pvr_path_pct": round(s_pp["mean"], 2),
            "pvr_graph_pct": round(s_pg["mean"], 2),
        },
    }

    # --- 2. Unweighted Heuristic (DFS Back-Edge) ---
    dfs_cut = cycle_break_dfs_backedge(sorted_nodes, canon_adj)
    row2 = evaluate_deterministic_method(
        "2. Unweighted Heuristic (DFS Back-Edge)",
        sorted_nodes, all_edges, dfs_cut,
        e_gold_pos, e_gold_pos_idx, idx_of, e_labeled,
        path_seed_offset=seed_base_offset * 10 + 2,
    )

    # --- 3. Weighted Min-S_llm Cut (Điểm LLM thuần trên G_raw) ---
    llm_cut = cycle_break_min_s_llm_pure(sorted_nodes, edges_llm)
    row3 = evaluate_deterministic_method(
        "3. Weighted Min-S_llm Cut (Điểm LLM thuần trên G_raw)",
        sorted_nodes, all_edges, llm_cut,
        e_gold_pos, e_gold_pos_idx, idx_of, e_labeled,
        path_seed_offset=seed_base_offset * 10 + 5,
    )

    # --- 4. Weighted Min-S_hybrid Cut (Ours) ---
    hyb_cut = cycle_break_min_s_hybrid_ours(sorted_nodes, edges_hyb)
    row4 = evaluate_deterministic_method(
        "4. Weighted Min-S_hybrid Cut (Ours)",
        sorted_nodes, all_edges, hyb_cut,
        e_gold_pos, e_gold_pos_idx, idx_of, e_labeled,
        path_seed_offset=(10 + scope_idx + 1) * 10 + 5,
    )

    return [row1, row2, row3, row4]


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(RQ3_OUT_DIR, exist_ok=True)

    with open(ORACLE_STF_PATH, "r", encoding="utf-8") as f:
        stf_ids = sorted(n["id"] for n in json.load(f)["nodes"])
    with open(ORACLE_WASH_PATH, "r", encoding="utf-8") as f:
        wash_ids = sorted(n["id"] for n in json.load(f)["nodes"])
    gold_concepts = load_core_concepts_only()
    all_244_ids = sorted(f"gold_{g['gold_id']}" for g in gold_concepts)

    labeled_rows, _ = load_ml_labeled_file(LABELED_EDGES_PATH, gold_concepts)
    with open(G_RAW_PATH, "r", encoding="utf-8") as f:
        g_raw = json.load(f)

    assert len(all_244_ids) == 244, f"Expected 244 concepts, got {len(all_244_ids)}"
    assert len(g_raw["unique_union_edges"]) == 4217, "Expected 4,217 Unique Union edges in g_raw_edges.json"

    e_gold_pos, e_labeled, _ = build_gold_edge_sets(labeled_rows, set(all_244_ids), minus1_is_a_to_b=True)
    assert len(e_gold_pos) == 1735, f"Expected 1,735 Gold+ edges, got {len(e_gold_pos)}"

    # scope_idx=2 preserves the exact RNG seed stream used for Unique Union
    unique_union_rows = run_scope(
        "unique_union", all_244_ids, g_raw["unique_union_edges"], e_gold_pos, e_labeled, scope_idx=2
    )
    output_scopes: Dict[str, List[Dict[str, Any]]] = {"unique_union": unique_union_rows}

    # Save JSON
    summary_json = {
        "metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_git_commit(),
            "git_dirty": get_git_dirty_status(),
            "g_raw_path": G_RAW_PATH,
            "g_raw_sha256": compute_file_sha256(G_RAW_PATH),
            "labeled_ground_truth": LABELED_EDGES_PATH,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
        "table3_unique_union": [
            {k: v for k, v in row.items() if k != "raw"}
            for row in output_scopes["unique_union"]
        ],
        "scopes_detailed": output_scopes,
    }
    json_path = os.path.join(RQ3_OUT_DIR, "rq3_cycle_breaking_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    # Save CSV with ONLY the exact 6 fields
    csv_path = os.path.join(RQ3_OUT_DIR, "rq3_table3_summary.csv")
    fieldnames = [
        "Phương pháp Cắt Chu Trình (Trên cùng đồ thị cố định G_raw)",
        "Tổng cạnh cắt (E_cut)",
        "Cạnh cắt có nhãn (n và tỉ lệ %)",
        "Cạnh gold+ bị cắt nhầm (Gold+ Lost)",
        "Độ chính xác cắt cạnh (P_cut [95% Wilson CI])",
        "Tỉ lệ vi phạm tiên quyết (PVR_path / PVR_graph)",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in output_scopes["unique_union"]:
            writer.writerow({
                fieldnames[0]: row["method"],
                fieldnames[1]: row["e_cut"],
                fieldnames[2]: row["labeled_cut"],
                fieldnames[3]: row["gold_pos_lost"],
                fieldnames[4]: row["p_cut"],
                fieldnames[5]: row["pvr"],
            })

    print("\n=== BẢNG 3: KẾT QUẢ CẮT CHU TRÌNH TRÊN G_RAW (UNIQUE UNION: 4,217 CẠNH) ===")
    for row in output_scopes["unique_union"]:
        print(
            f"{row['method']:<56} | {row['e_cut']:>14} | {row['labeled_cut']:>15} | "
            f"{row['gold_pos_lost']:>12} | {row['p_cut']:>27} | {row['pvr']:>16}"
        )
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV : {csv_path}")


if __name__ == "__main__":
    main()
