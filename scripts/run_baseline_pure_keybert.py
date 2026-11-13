import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gc
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import uuid

import torch
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings
from app.core.embedding import embed_model
from app.core.text_utils import normalize_concept_key
from scripts.run_json_benchmark import (
    _singularize_en,
    load_core_concepts_gold,
    load_mooc_jsonl,
    prepare_chunks_with_video_mapping,
)
from scripts.run_rq1_keybert_csv import (
    compute_strict_gold_reference,
    get_git_commit,
    get_library_versions,
    print_first_n_lines_of_csv,
    write_csv_utf8_bom,
)


def run_pure_keybert_course(
    kw_model: KeyBERT,
    device_str: str,
    jsonl_path: str,
    course_tag: str,
    out_dir: str,
    ngram_range: Tuple[int, int] = (1, 2),
    top_n: int = 5,
    max_videos: Optional[int] = None,
    gold_concepts: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Chạy baseline THUẦN thư viện KeyBERT:
    - Không dùng app/concept_extraction/candidates.py
    - Không dùng app/concept_extraction/merger.py (không gộp 4 tầng số nhiều / fuzzy / acronym / cosine)
    - Không đọc/ghi bất kỳ cache nào (.cache)
    - Gọi trực tiếp kw_model.extract_keywords(..., keyphrase_ngram_range=(1, 2), stop_words='english', top_n=5)
    - Chỉ gộp các từ khóa trùng khớp chính xác 100% tên (case-insensitive exact string deduplication) giữa các chunk.
    """
    t_total_start = time.perf_counter()

    # 1. Load & làm sạch phụ đề
    print(f"[{course_tag}] 1/4 Đang đọc & làm sạch phụ đề từ {jsonl_path}...", flush=True)
    t0 = time.perf_counter()
    pages, video_meta_map, subtitle_tag_stats = load_mooc_jsonl(jsonl_path)
    if max_videos is not None and max_videos > 0:
        pages = pages[:max_videos]
        allowed_vids = {vid for vid, _ in pages}
        video_meta_map = {k: v for k, v in video_meta_map.items() if k in allowed_vids}
    t_load_clean = time.perf_counter() - t0
    print(f"[{course_tag}]   ✔ Đã nạp {len(pages)} videos ({t_load_clean:.2f}s)", flush=True)

    doc_id = f"__pure_kb_{course_tag}__"
    course_id = f"__pure_kb_course_{course_tag}__"

    # 2. Cắt chunk
    print(f"[{course_tag}] 2/4 Đang cắt chunk (CHUNK_TOKENS={settings.CHUNK_TOKENS}, OVERLAP={settings.CHUNK_OVERLAP})...", flush=True)
    t0 = time.perf_counter()
    chunks, chunk_to_video_map = prepare_chunks_with_video_mapping(
        pages=pages,
        video_meta_map=video_meta_map,
        doc_id=doc_id,
        course_id=course_id,
    )
    t_chunk = time.perf_counter() - t0
    print(f"[{course_tag}]   ✔ Đã cắt thành {len(chunks)} chunks ({t_chunk:.2f}s)", flush=True)

    # 3. Gọi trực tiếp thư viện KeyBERT thuần
    print(
        f"[{course_tag}] 3/4 Đang gọi thuần thư viện KeyBERT.extract_keywords "
        f"(keyphrase_ngram_range={ngram_range}, stop_words='english', top_n={top_n}, use_mmr=False)...",
        flush=True,
    )
    t0 = time.perf_counter()
    chunk_texts = [c["text"] for c in chunks]
    keywords_list = kw_model.extract_keywords(
        docs=chunk_texts,
        keyphrase_ngram_range=ngram_range,
        stop_words="english",
        top_n=top_n,
        use_mmr=False,
        use_maxsum=False,
    )
    if (
        isinstance(keywords_list, list)
        and len(keywords_list) > 0
        and not isinstance(keywords_list[0], list)
    ):
        if len(chunk_texts) == 1:
            keywords_list = [keywords_list]
    t_keybert = time.perf_counter() - t0
    print(f"[{course_tag}]   ✔ KeyBERT.extract_keywords xong ({t_keybert:.2f}s)", flush=True)

    # 4. Gom kết quả và chỉ khử trùng lặp chuỗi chính xác 100% (không dùng merger.py)
    print(f"[{course_tag}] 4/4 Đang đóng gói CSV (chỉ khử trùng lặp tên chính xác 100%, không dùng merger 4 tầng)...", flush=True)
    t0 = time.perf_counter()

    chunks_csv_rows: List[Dict[str, Any]] = []
    chunk_idx_to_video: Dict[int, Tuple[int, str]] = {}
    for c in chunks:
        vmeta = chunk_to_video_map[c["id"]]
        chunk_idx_to_video[c["index"]] = (vmeta["video_ID"], vmeta["title"])
        chunks_csv_rows.append({
            "chunk_id": c["id"],
            "chunk_index": c["index"],
            "video_ID": vmeta["video_ID"],
            "video_title": vmeta["title"],
            "char_start": c["char_start"],
            "char_end": c["char_end"],
            "text": c["text"],
        })

    raw_candidates_csv_rows: List[Dict[str, Any]] = []
    # Khử trùng lặp chính xác theo chuỗi chữ thường
    grouped_by_exact_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for c, kw_tuples in zip(chunks, keywords_list):
        vid = c["page"]
        for rank_idx, (cand_text, kb_score) in enumerate(kw_tuples, start=1):
            cand_clean = cand_text.strip()
            if not cand_clean:
                continue
            raw_candidates_csv_rows.append({
                "chunk_id": c["id"],
                "video_ID": vid,
                "candidate": cand_clean,
                "keybert_score": round(float(kb_score), 4),
                "rank_in_chunk": rank_idx,
            })
            exact_key = " ".join(cand_clean.lower().split())
            grouped_by_exact_name[exact_key].append({
                "canonical": cand_clean,
                "chunk_id": c["id"],
                "chunk_index": c["index"],
                "video_ID": vid,
                "score": float(kb_score),
            })

    concepts_unsorted: List[Dict[str, Any]] = []
    for exact_key, occurrences in grouped_by_exact_name.items():
        first_chunk_idx = min(x["chunk_index"] for x in occurrences)
        first_vid, first_vtitle = chunk_idx_to_video.get(first_chunk_idx, (-1, ""))
        unique_chunks = {x["chunk_id"] for x in occurrences}
        scores = [x["score"] for x in occurrences]
        concepts_unsorted.append({
            "concept_id": str(uuid.uuid4()),
            "canonical_name": exact_key,
            "aliases": "",
            "first_chunk_index": first_chunk_idx,
            "first_video_ID": first_vid,
            "first_video_title": first_vtitle,
            "n_chunks_mentioned": len(unique_chunks),
            "n_mentions": len(occurrences),
            "max_keybert_score": round(max(scores), 4),
            "mean_keybert_score": round(sum(scores) / len(scores), 4),
            "merged_from_n_candidates": len(occurrences),
        })

    concepts_csv_rows = sorted(
        concepts_unsorted,
        key=lambda r: (r["first_chunk_index"], r["canonical_name"]),
    )
    t_post = time.perf_counter() - t0

    os.makedirs(out_dir, exist_ok=True)
    chunks_csv_path = os.path.join(out_dir, "chunks.csv")
    raw_cands_csv_path = os.path.join(out_dir, "raw_candidates.csv")
    concepts_csv_path = os.path.join(out_dir, "concepts.csv")
    metadata_json_path = os.path.join(out_dir, "run_metadata.json")

    write_csv_utf8_bom(
        chunks_csv_path,
        ["chunk_id", "chunk_index", "video_ID", "video_title", "char_start", "char_end", "text"],
        chunks_csv_rows,
    )
    write_csv_utf8_bom(
        raw_cands_csv_path,
        ["chunk_id", "video_ID", "candidate", "keybert_score", "rank_in_chunk"],
        raw_candidates_csv_rows,
    )
    write_csv_utf8_bom(
        concepts_csv_path,
        [
            "concept_id",
            "canonical_name",
            "aliases",
            "first_chunk_index",
            "first_video_ID",
            "first_video_title",
            "n_chunks_mentioned",
            "n_mentions",
            "max_keybert_score",
            "mean_keybert_score",
            "merged_from_n_candidates",
        ],
        concepts_csv_rows,
    )

    total_duration = time.perf_counter() - t_total_start
    strict_gold_ref = None
    if gold_concepts is not None:
        strict_gold_ref = compute_strict_gold_reference(concepts_csv_rows, gold_concepts, pages)

    metadata = {
        "configuration_name": "rq1_baseline_pure_keybert",
        "description": "Baseline thuần thư viện KeyBERT (không dùng candidates.py custom, không dùng merger.py 4 tầng, không dùng cache)",
        "course_tag": course_tag,
        "jsonl_path": jsonl_path,
        "max_videos_limit": max_videos,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "library_versions": get_library_versions(),
        "embedding_model": {
            "model_name": "BAAI/bge-m3",
            "device": device_str,
        },
        "chunking_parameters": {
            "CHUNK_TOKENS": settings.CHUNK_TOKENS,
            "CHUNK_OVERLAP": settings.CHUNK_OVERLAP,
            "ENABLE_HEADER_CLEANING": settings.ENABLE_HEADER_CLEANING,
        },
        "pure_keybert_parameters": {
            "keyphrase_ngram_range": list(ngram_range),
            "stop_words": "english",
            "top_n": top_n,
            "use_mmr": False,
            "use_maxsum": False,
            "deduplication": "exact_lowercase_string_only (no 4-tier merger)",
        },
        "counts": {
            "n_videos": len(pages),
            "n_chunks": len(chunks_csv_rows),
            "n_raw_candidates": len(raw_candidates_csv_rows),
            "n_unique_concepts": len(concepts_csv_rows),
        },
        "phase_timings_seconds": {
            "load_and_clean_subtitles_s": round(t_load_clean, 4),
            "chunking_s": round(t_chunk, 4),
            "pure_keybert_extract_s": round(t_keybert, 4),
            "exact_dedup_and_export_s": round(t_post, 4),
            "total_duration_s": round(total_duration, 4),
        },
        "removed_subtitle_tags_stats": subtitle_tag_stats,
        "strict_core_concepts_ml_reference": strict_gold_ref,
    }

    with open(metadata_json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return {
        "out_dir": out_dir,
        "chunks_csv_path": chunks_csv_path,
        "raw_cands_csv_path": raw_cands_csv_path,
        "concepts_csv_path": concepts_csv_path,
        "metadata_json_path": metadata_json_path,
        "metadata": metadata,
    }


def main():
    parser = argparse.ArgumentParser(description="Chạy Baseline THUẦN thư viện KeyBERT (không cache, không merger 4 tầng)")
    parser.add_argument(
        "--stanford-jsonl",
        default="data/benchmark/Captions_machine-learning_Stanford.json",
    )
    parser.add_argument(
        "--washington-jsonl",
        default="data/benchmark/Captions_machine-learning_Washington.json",
    )
    parser.add_argument(
        "--core-concepts",
        default="data/benchmark/CoreConcepts_ML",
    )
    parser.add_argument(
        "--base-out-dir",
        default="benchmark_outputs/rq1_baseline_pure_keybert",
    )
    parser.add_argument("--top-n", type=int, default=5, help="Số từ khóa mỗi chunk (mặc định thư viện KeyBERT: 5)")
    args = parser.parse_args()

    # Khởi tạo mới hoàn toàn mô hình SentenceTransformer và KeyBERT (không qua singleton cũ hay diskcache)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        device = "cuda"
        model_kwargs = {"torch_dtype": torch.float16}
    else:
        device = "cpu"
        model_kwargs = {}

    print(f"Đang khởi tạo mới SentenceTransformer('BAAI/bge-m3') và KeyBERT trên {device} (không dùng cache)...", flush=True)
    st_model = SentenceTransformer("BAAI/bge-m3", device=device, model_kwargs=model_kwargs if model_kwargs else None)
    # Gán vào embed_model._model để hàm chunk_document lấy được tokenizer đếm token
    embed_model._model = st_model
    kw_model = KeyBERT(model=st_model)
    device_str = str(st_model.device)
    print(f"✔ Đã khởi tạo xong KeyBERT thuần (device={device_str})", flush=True)

    gold_concepts = (
        load_core_concepts_gold(args.core_concepts)
        if os.path.exists(args.core_concepts)
        else None
    )

    course_refs = {}
    for tag, path in (
        ("stanford", args.stanford_jsonl),
        ("washington", args.washington_jsonl),
    ):
        out_dir = os.path.join(args.base_out_dir, tag)
        print("\n=================================================================", flush=True)
        print(f"▶ CHẠY BASELINE THUẦN KEYBERT: {tag.upper()} ({path})", flush=True)
        print("=================================================================", flush=True)
        res = run_pure_keybert_course(
            kw_model=kw_model,
            device_str=device_str,
            jsonl_path=path,
            course_tag=tag,
            out_dir=out_dir,
            ngram_range=(1, 2),
            top_n=args.top_n,
            max_videos=None,
            gold_concepts=gold_concepts,
        )
        cnt = res["metadata"]["counts"]
        timings = res["metadata"]["phase_timings_seconds"]
        ref = res["metadata"]["strict_core_concepts_ml_reference"]
        course_refs[tag] = ref

        print(
            f"\n[KẾT QUẢ BASELINE THUẦN KEYBERT - {tag.upper()}]\n"
            f"  • Thư mục xuất: {out_dir}\n"
            f"  • Số video: {cnt['n_videos']}\n"
            f"  • Số chunk: {cnt['n_chunks']}\n"
            f"  • Số ứng viên thô (top_n={args.top_n}): {cnt['n_raw_candidates']}\n"
            f"  • Số khái niệm duy nhất (exact dedup): {cnt['n_unique_concepts']}\n"
            f"  • Thời gian chạy từng pha (giây): {timings}",
            flush=True,
        )
        if ref:
            print(
                f"  • [Tham khảo] Khớp CHẶT với CoreConcepts_ML (riêng khóa {tag}):\n"
                f"      - Có mặt trong văn bản khóa {tag}: {ref['gold_present_in_course_text']} / {ref['total_gold_concepts']}\n"
                f"      - Khớp chặt (trên số có mặt): {ref['strict_matched_in_course_text']} / {ref['gold_present_in_course_text']} ({ref['strict_recall_in_course_text']*100:.2f}%)\n"
                f"      - Khớp chặt (trên toàn bộ 244): {ref['strict_matched_all_244']} / {ref['total_gold_concepts']} ({ref['strict_recall_all_244']*100:.2f}%)",
                flush=True,
            )

    if gold_concepts is not None and "stanford" in course_refs and "washington" in course_refs:
        ref_st = course_refs["stanford"]
        ref_wa = course_refs["washington"]
        m_st = set(ref_st["matched_gold_canonicals"])
        m_wa = set(ref_wa["matched_gold_canonicals"])
        pr_st = set(ref_st["present_gold_canonicals"])
        pr_wa = set(ref_wa["present_gold_canonicals"])
        m_u = sorted(m_st | m_wa)
        pr_u = sorted(pr_st | pr_wa)

        comb = {
            "configuration_name": "rq1_baseline_pure_keybert",
            "rule": "Unified Strict Match: concept must be present verbatim in that course text AND strictly matched (casefold, hyphen->space, English singularization, no fuzzy) in that course concepts.csv",
            "parameters": {
                "model": "BAAI/bge-m3",
                "keyphrase_ngram_range": [1, 2],
                "stop_words": "english",
                "top_n": args.top_n,
                "use_mmr": False,
                "deduplication": "exact_lowercase_string_only",
            },
            "stanford": {
                "present": len(pr_st),
                "matched": len(m_st),
                "recall_on_present": round(len(m_st) / len(pr_st), 4),
                "recall_on_244": round(len(m_st) / 244, 4),
            },
            "washington": {
                "present": len(pr_wa),
                "matched": len(m_wa),
                "recall_on_present": round(len(m_wa) / len(pr_wa), 4),
                "recall_on_244": round(len(m_wa) / 244, 4),
            },
            "combined_union": {
                "present_union": len(pr_u),
                "present_intersection": len(pr_st & pr_wa),
                "present_only_stanford": len(pr_st - pr_wa),
                "present_only_washington": len(pr_wa - pr_st),
                "matched_union": len(m_u),
                "matched_intersection": len(m_st & m_wa),
                "matched_only_stanford": len(m_st - m_wa),
                "matched_only_washington": len(m_wa - m_st),
                "recall_on_244": round(len(m_u) / 244, 4),
                "matched_gold_canonicals": m_u,
            },
        }
        comb_path = os.path.join(args.base_out_dir, "combined_summary.json")
        with open(comb_path, "w", encoding="utf-8") as f_comb:
            json.dump(comb, f_comb, ensure_ascii=False, indent=2)

        print(
            f"\n=================================================================\n"
            f"▶ [TỔNG HỢP BASELINE THUẦN KEYBERT: STANFORD ∪ WASHINGTON vs. 244 CoreConcepts_ML]\n"
            f"  • Stanford:   {len(m_st)} / {len(pr_st)} ({len(m_st)/len(pr_st)*100:.2f}%) | trên 244: {len(m_st)} / 244 ({len(m_st)/244*100:.2f}%)\n"
            f"  • Washington: {len(m_wa)} / {len(pr_wa)} ({len(m_wa)/len(pr_wa)*100:.2f}%) | trên 244: {len(m_wa)} / 244 ({len(m_wa)/244*100:.2f}%)\n"
            f"  • Gộp (Union): {len(m_u)} / 244 ({len(m_u)/244*100:.2f}%) (Chỉ St: {len(m_st - m_wa)}, Chung: {len(m_st & m_wa)}, Chỉ Wa: {len(m_wa - m_st)})\n"
            f"  • Đã lưu tại: {comb_path}\n"
            f"=================================================================",
            flush=True,
        )


if __name__ == "__main__":
    main()
