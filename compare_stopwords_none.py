import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import csv
from collections import defaultdict
from datetime import datetime, timezone
import importlib.metadata
import json
import random
import re
import time
from typing import Any, Dict, List, Set, Tuple
import uuid

import keybert
import sentence_transformers
import torch

from baseline_keybert import (
    compute_file_sha256,
    get_git_info,
    init_keybert_model,
    set_global_seed,
    write_csv_utf8_sig,
)


def _singularize_word(w: str) -> str:
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ses") or w.endswith("xes") or w.endswith("zes"):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and not w.endswith("us"):
        return w[:-1]
    return w


def normalize_concept(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[-_/]", " ", t)
    t = re.sub(r"[^a-z0-9\s]", "", t)
    words = [_singularize_word(w) for w in t.split() if w]
    return " ".join(words)


def load_gold_244(gold_path: str = "data/benchmark/CoreConcepts_ML") -> List[str]:
    gold = []
    with open(gold_path, "r", encoding="utf-8") as f:
        for line in f:
            c = line.strip()
            if c:
                gold.append(c)
    return gold


def check_verbatim_ratio(concepts_rows: List[Dict[str, Any]], chunk_rows: List[Dict[str, str]]) -> Tuple[int, int, float]:
    chunks_map = {int(r["chunk_index"]): " ".join(r["text"].split()).lower() for r in chunk_rows}
    verbatim_cnt = 0
    total = len(concepts_rows)
    for r in concepts_rows:
        c = r["canonical_name"].lower()
        fc_idx = int(r["first_chunk_index"])
        txt = chunks_map.get(fc_idx, "")
        if re.search(rf"\b{re.escape(c)}\b", txt):
            verbatim_cnt += 1
    ratio = (verbatim_cnt / total * 100.0) if total > 0 else 0.0
    return verbatim_cnt, total, round(ratio, 2)


def run_single_nostop(
    kw_model: Any,
    model_name: str,
    actual_device: str,
    actual_dtype: str,
    chunks_csv: str,
    out_dir: str,
    ngram_min: int,
    ngram_max: int,
    top_n: int = 5,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    t_start = time.perf_counter()
    set_global_seed(seed)

    with open(chunks_csv, "r", encoding="utf-8-sig", newline="") as f:
        chunk_rows: List[Dict[str, str]] = list(csv.DictReader(f))

    chunk_texts: List[str] = [row["text"] for row in chunk_rows]

    t_extract_start = time.perf_counter()
    keywords_list = kw_model.extract_keywords(
        docs=chunk_texts,
        keyphrase_ngram_range=(ngram_min, ngram_max),
        stop_words=None,
        top_n=top_n,
        use_mmr=False,
        use_maxsum=False,
    )
    if len(chunk_texts) == 1 and (not keywords_list or not isinstance(keywords_list[0], list)):
        keywords_list = [keywords_list]
    extract_duration_s = time.perf_counter() - t_extract_start

    raw_candidates_rows: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Tuple[int, int, str, float]]] = defaultdict(list)

    for row, kw_tuples in zip(chunk_rows, keywords_list):
        chunk_id = row["chunk_id"]
        chunk_index = int(row["chunk_index"])
        video_id = int(row["video_ID"])
        for rank_idx, (cand_str, score_val) in enumerate(kw_tuples, start=1):
            candidate_clean = cand_str.strip()
            score_float = float(score_val)
            raw_candidates_rows.append(
                {
                    "chunk_id": chunk_id,
                    "video_ID": video_id,
                    "candidate": candidate_clean,
                    "keybert_score": round(score_float, 4),
                    "rank_in_chunk": rank_idx,
                }
            )
            canonical = " ".join(candidate_clean.lower().split())
            if canonical:
                grouped[canonical].append((chunk_index, video_id, chunk_id, score_float))

    concepts_rows: List[Dict[str, Any]] = []
    for canonical, items in grouped.items():
        items_sorted = sorted(items, key=lambda x: x[0])
        first_chunk_index = items_sorted[0][0]
        first_video_id = items_sorted[0][1]
        n_chunks_mentioned = len({x[2] for x in items})
        scores = [x[3] for x in items]
        max_score = round(max(scores), 4)
        mean_score = round(sum(scores) / len(scores), 4)
        concept_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, canonical))
        concepts_rows.append(
            {
                "concept_id": concept_id,
                "canonical_name": canonical,
                "first_chunk_index": first_chunk_index,
                "first_video_ID": first_video_id,
                "n_chunks_mentioned": n_chunks_mentioned,
                "max_keybert_score": max_score,
                "mean_keybert_score": mean_score,
            }
        )

    concepts_rows.sort(key=lambda r: (-r["max_keybert_score"], r["canonical_name"]))

    os.makedirs(out_dir, exist_ok=True)
    write_csv_utf8_sig(
        os.path.join(out_dir, "raw_candidates.csv"),
        ["chunk_id", "video_ID", "candidate", "keybert_score", "rank_in_chunk"],
        raw_candidates_rows,
    )
    write_csv_utf8_sig(
        os.path.join(out_dir, "concepts.csv"),
        [
            "concept_id",
            "canonical_name",
            "first_chunk_index",
            "first_video_ID",
            "n_chunks_mentioned",
            "max_keybert_score",
            "mean_keybert_score",
        ],
        concepts_rows,
    )

    kb_ver = getattr(keybert, "__version__", None) or importlib.metadata.version("keybert")
    git_commit, git_dirty = get_git_info()
    total_duration_s = time.perf_counter() - t_start

    metadata: Dict[str, Any] = {
        "preset": "bge-m3",
        "embedding_model": model_name,
        "versions": {
            "keybert": kb_ver,
            "sentence_transformers": sentence_transformers.__version__,
            "torch": torch.__version__,
        },
        "device": actual_device,
        "dtype": actual_dtype,
        "seed": seed,
        "extract_keywords_params": {
            "keyphrase_ngram_range": [ngram_min, ngram_max],
            "stop_words": None,
            "top_n": top_n,
            "use_mmr": False,
            "use_maxsum": False,
        },
        "counts": {
            "n_chunks": len(chunk_rows),
            "n_raw_candidates": len(raw_candidates_rows),
            "n_unique_concepts": len(concepts_rows),
        },
        "timings_seconds": {
            "extract_keywords_s": round(extract_duration_s, 4),
            "total_duration_s": round(total_duration_s, 4),
        },
        "git": {
            "commit": git_commit,
            "dirty": git_dirty,
        },
        "input_chunks_csv": {
            "path": chunks_csv,
            "sha256": compute_file_sha256(chunks_csv),
        },
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(os.path.join(out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return concepts_rows, chunk_rows


def evaluate_recall_on_244(
    concepts_st: List[Dict[str, Any]],
    chunks_st: List[Dict[str, str]],
    concepts_wa: List[Dict[str, Any]],
    chunks_wa: List[Dict[str, str]],
    gold_244: List[str],
) -> Dict[str, Any]:
    full_st = " ".join(" ".join(r["text"].split()).lower() for r in chunks_st)
    full_wa = " ".join(" ".join(r["text"].split()).lower() for r in chunks_wa)

    norm_st: Set[str] = {normalize_concept(r["canonical_name"]) for r in concepts_st}
    norm_wa: Set[str] = {normalize_concept(r["canonical_name"]) for r in concepts_wa}

    st_matched = []
    wa_matched = []
    union_matched = []

    for g in gold_244:
        g_low = g.lower()
        g_norm = normalize_concept(g)
        present_st = bool(re.search(rf"\b{re.escape(g_low)}\b", full_st))
        present_wa = bool(re.search(rf"\b{re.escape(g_low)}\b", full_wa))

        m_st = present_st and (g_norm in norm_st)
        m_wa = present_wa and (g_norm in norm_wa)

        if m_st:
            st_matched.append(g)
        if m_wa:
            wa_matched.append(g)
        if m_st or m_wa:
            union_matched.append(g)

    st_present_count = sum(
        1 for g in gold_244 if re.search(rf"\b{re.escape(normalize_concept(g))}\b", normalize_concept(full_st))
    )
    wa_present_count = sum(
        1 for g in gold_244 if re.search(rf"\b{re.escape(normalize_concept(g))}\b", normalize_concept(full_wa))
    )

    return {
        "n_unique_stanford": len(concepts_st),
        "n_unique_washington": len(concepts_wa),
        "stanford_gold_present": st_present_count,
        "washington_gold_present": wa_present_count,
        "union_gold_present": len(gold_244),
        "stanford_matched": len(st_matched),
        "stanford_recall_in_course_179": round(len(st_matched) / st_present_count, 4) if st_present_count else 0.0,
        "stanford_recall_244": round(len(st_matched) / len(gold_244), 4),
        "washington_matched": len(wa_matched),
        "washington_recall_in_course_178": round(len(wa_matched) / wa_present_count, 4) if wa_present_count else 0.0,
        "washington_recall_244": round(len(wa_matched) / len(gold_244), 4),
        "union_matched": len(union_matched),
        "union_recall_244": round(len(union_matched) / len(gold_244), 4),
        "matched_list": sorted(union_matched),
    }


def main() -> None:
    print("Dang khoi tao mo hinh BAAI/bge-m3...")
    kw_model, model_name, actual_device, actual_dtype = init_keybert_model("bge-m3")
    gold_244 = load_gold_244()

    configs = [
        ("bge-m3_n12_nostop", 1, 2),
        ("bge-m3_n13_nostop", 1, 3),
        ("bge-m3_n14_nostop", 1, 4),
    ]

    comparison_results: Dict[str, Any] = {}

    for cfg_name, n_min, n_max in configs:
        print(f"\n=== Dang chay {cfg_name} (ngram=({n_min},{n_max}), stop_words=None) ===")
        st_out = f"benchmark_outputs/baseline_matrix/stanford/{cfg_name}"
        wa_out = f"benchmark_outputs/baseline_matrix/washington/{cfg_name}"

        st_concepts, st_chunks = run_single_nostop(
            kw_model,
            model_name,
            actual_device,
            actual_dtype,
            "benchmark_outputs/rq1_keybert_only/stanford/chunks.csv",
            st_out,
            n_min,
            n_max,
        )
        st_v_cnt, st_v_tot, st_v_pct = check_verbatim_ratio(st_concepts, st_chunks)
        print(f"  [Stanford]   Unique: {len(st_concepts)} | Verbatim: {st_v_cnt}/{st_v_tot} ({st_v_pct}%)")

        wa_concepts, wa_chunks = run_single_nostop(
            kw_model,
            model_name,
            actual_device,
            actual_dtype,
            "benchmark_outputs/rq1_keybert_only/washington/chunks.csv",
            wa_out,
            n_min,
            n_max,
        )
        wa_v_cnt, wa_v_tot, wa_v_pct = check_verbatim_ratio(wa_concepts, wa_chunks)
        print(f"  [Washington] Unique: {len(wa_concepts)} | Verbatim: {wa_v_cnt}/{wa_v_tot} ({wa_v_pct}%)")

        eval_res = evaluate_recall_on_244(st_concepts, st_chunks, wa_concepts, wa_chunks, gold_244)
        eval_res["stanford_verbatim_pct"] = st_v_pct
        eval_res["washington_verbatim_pct"] = wa_v_pct
        eval_res["top15_stanford_examples"] = [r["canonical_name"] for r in st_concepts[:15]]
        eval_res["random15_stanford_examples"] = [
            r["canonical_name"] for r in random.Random(42).sample(st_concepts, min(15, len(st_concepts)))
        ]
        comparison_results[cfg_name] = eval_res

        print(
            f"  => Recall 244: Stanford = {eval_res['stanford_matched']}/244 ({eval_res['stanford_recall_244']*100:.2f}%), "
            f"Washington = {eval_res['washington_matched']}/244 ({eval_res['washington_recall_244']*100:.2f}%), "
            f"Union = {eval_res['union_matched']}/244 ({eval_res['union_recall_244']*100:.2f}%)"
        )

    out_summary_path = "benchmark_outputs/baseline_matrix/stopwords_none_comparison.json"
    with open(out_summary_path, "w", encoding="utf-8") as f:
        json.dump(comparison_results, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] Da luu ket qua so sanh stop_words=None tai: {out_summary_path}")


if __name__ == "__main__":
    main()
