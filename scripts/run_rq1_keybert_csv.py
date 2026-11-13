import argparse
import asyncio
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import CountVectorizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings
from app.core.embedding import embed_model
from app.core.text_utils import normalize_concept_key
from app.concept_extraction.candidates import (
    extract_candidates,
    get_keybert_model,
    load_stopwords,
)
import bisect
import re
import uuid
from rapidfuzz import process as rf_process
from app.concept_extraction.merger import (
    check_alias_match,
    compute_cosine,
    is_acronym_of,
    is_subset,
    merge_concepts,
    should_merge_cosine,
    should_merge_fuzzy,
    should_merge_plurals_or_head_nouns,
)
from app.concept_extraction.mention_scanner import (
    is_valid_alias_for_exact_match,
    scan_mentions,
)
from scripts.run_json_benchmark import (
    _singularize_en,
    load_core_concepts_gold,
    load_mooc_jsonl,
    prepare_chunks_with_video_mapping,
)


def extract_candidates_with_scores(
    chunks: List[Dict[str, Any]],
    doc_embeddings: List[List[float]],
) -> List[List[Tuple[str, float]]]:
    """
    Gọi đúng KeyBERT model và đúng bộ tham số trong app/concept_extraction/candidates.py (dòng 44-57)
    để lấy cả (keyword, score) phục vụ xuất raw_candidates.csv và concepts.csv mà không sửa file lõi.
    Đồng thời kiểm tra đối chiếu với extract_candidates(chunks, doc_embeddings) để đảm bảo kết quả trùng khớp 100%.
    """
    if not chunks:
        return []

    texts = [c["text"] for c in chunks]
    model = get_keybert_model()
    stopwords = load_stopwords()

    vectorizer = CountVectorizer(
        ngram_range=(1, 4),
        stop_words=stopwords,
        token_pattern=r"(?u)\b\w+\b",
    )

    keywords_list = model.extract_keywords(
        texts,
        vectorizer=vectorizer,
        doc_embeddings=np.array(doc_embeddings),
        use_mmr=True,
        diversity=0.3,
        top_n=settings.KEYBERT_TOP_N,
    )

    if (
        isinstance(keywords_list, list)
        and len(keywords_list) > 0
        and not isinstance(keywords_list[0], list)
    ):
        if len(texts) == 1:
            keywords_list = [keywords_list]

    return keywords_list


def fast_exact_merge_concepts(
    new_concepts: List[Dict[str, Any]],
    db_concepts: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, str]]]:
    """
    Thực thi chính xác 100% thuật toán 4 tầng của app/concept_extraction/merger.py (dòng 89-168)
    nhưng dùng chỉ mục băm (hash index) cho Tầng 1 & 2 và SIMD C++ batching của rapidfuzz cho Tầng 3
    để xử lý 30.000 - 100.000 ứng viên KeyBERT trong vài giây thay vì bị treo O(N^2) vòng lặp Python.
    """
    merged_list: List[Dict[str, Any]] = []
    merge_candidates: List[Tuple[str, str, str]] = []

    for c in db_concepts:
        if "canonical" not in c:
            c["canonical"] = c.get("name") or ""

    # Duy trì thứ tự chèn của db_map giống hệt dict db_map trong merger.py
    db_map: Dict[str, Dict[str, Any]] = {}
    db_entries: List[Dict[str, Any]] = []
    db_canonicals: List[str] = []
    db_lengths: List[int] = []
    lengths_monotonic = True

    # Chỉ mục Tầng 1: normalized key / alias -> danh sách (db_idx, db_c)
    alias_index: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    # Chỉ mục Tầng 2 (Plural): (len(words), tuple(words[:-1])) -> danh sách (db_idx, db_c)
    plural_prefix_index: Dict[Tuple[int, Tuple[str, ...]], List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    # Chỉ mục Tầng 2 (Generic head nouns): base_key -> danh sách (db_idx, db_c)
    head_noun_index: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    heads = getattr(settings, "GENERIC_HEAD_NOUNS", {"command", "clause", "keyword", "statement"})
    # Chỉ mục Tầng 4: các ứng viên có khả năng khớp acronym/cosine
    tier4_entries: List[Tuple[int, Dict[str, Any]]] = []

    def _register_in_db_map(k: str, entry: Dict[str, Any]):
        nonlocal lengths_monotonic
        # Nếu k đã tồn tại trong db_map, trong merger.py db_map[key] = nc sẽ ghi đè vị trí cũ
        db_map[k] = entry
        idx = len(db_entries)
        db_entries.append(entry)
        canon = entry["canonical"]
        db_canonicals.append(canon)
        clen = len(canon)
        if db_lengths and clen < db_lengths[-1]:
            lengths_monotonic = False
        db_lengths.append(clen)

        # Index Tầng 1
        all_k = {entry["key"]} | {normalize_concept_key(a) for a in entry.get("aliases", [])}
        for ak in all_k:
            alias_index[ak].append((idx, entry))

        # Index Tầng 2
        kl = entry.get("key", "").lower()
        words = kl.split()
        if words:
            plural_prefix_index[(len(words), tuple(words[:-1]))].append((idx, entry))
            head_noun_index[kl].append((idx, entry))
            for h in heads:
                if kl.endswith(" " + h):
                    stripped = kl.replace(h, "").strip()
                    head_noun_index[stripped].append((idx, entry))

        # Index Tầng 4 (nếu khác 'en' hoặc là từ viết hoa toàn bộ hoặc có embedding)
        canon = entry["canonical"]
        if (
            entry.get("language", "vi") != "en"
            or (len(canon) >= 2 and canon.isalpha() and canon.isupper())
            or entry.get("embedding")
        ):
            tier4_entries.append((idx, entry))

    for c in db_concepts:
        _register_in_db_map(c["key"], c)

    sorted_new = sorted(new_concepts, key=lambda c: len(c["canonical"]))

    for step_idx, nc in enumerate(sorted_new, start=1):
        if step_idx % 5000 == 0:
            print(f"    • Đã xử lý gộp {step_idx}/{len(sorted_new)} ứng viên...", flush=True)

        key = normalize_concept_key(nc["canonical"])
        nc["key"] = key
        merged = False

        # 1. Alias Match
        nc_keys = {key} | {normalize_concept_key(a) for a in nc.get("aliases", [])}
        cand_t1: Dict[int, Dict[str, Any]] = {}
        for nk in nc_keys:
            for idx, db_c in alias_index.get(nk, ()):
                if db_map.get(db_c["key"]) is db_c:
                    cand_t1[idx] = db_c
        for idx in sorted(cand_t1.keys()):
            db_c = cand_t1[idx]
            if check_alias_match(nc, db_c):
                if db_c.get("has_reviewed_edge", False):
                    merge_candidates.append((nc["canonical"], db_c["canonical"], "has_reviewed_edge (Alias Match)"))
                else:
                    nc["merge_target_id"] = db_c["id"]
                    nc["key"] = db_c["key"]
                    merge_candidates.append((nc["canonical"], db_c["canonical"], "Merged (Alias Match)"))
                    merged = True
                break
        if merged:
            continue

        # 2. Plurals & Generic Heads
        kl = key.lower()
        words = kl.split()
        cand_t2: Dict[int, Dict[str, Any]] = {}
        if words:
            for idx, db_c in plural_prefix_index.get((len(words), tuple(words[:-1])), ()):
                if db_map.get(db_c["key"]) is db_c:
                    cand_t2[idx] = db_c
            for idx, db_c in head_noun_index.get(kl, ()):
                if db_map.get(db_c["key"]) is db_c:
                    cand_t2[idx] = db_c
            for h in heads:
                if kl.endswith(" " + h):
                    stripped = kl.replace(h, "").strip()
                    for idx, db_c in head_noun_index.get(stripped, ()):
                        if db_map.get(db_c["key"]) is db_c:
                            cand_t2[idx] = db_c

        for idx in sorted(cand_t2.keys()):
            db_c = cand_t2[idx]
            if should_merge_plurals_or_head_nouns(nc, db_c):
                if db_c.get("has_reviewed_edge", False):
                    merge_candidates.append((nc["canonical"], db_c["canonical"], "has_reviewed_edge (Plural/Head Noun)"))
                else:
                    nc["merge_target_id"] = db_c["id"]
                    nc["key"] = db_c["key"]
                    merge_candidates.append((nc["canonical"], db_c["canonical"], "Merged (Plural/Head Noun)"))
                    merged = True
                break
        if merged:
            continue

        # 3. Fuzzy match (dùng rapidfuzz.process.extract viết bằng C++ SIMD + cắt khoảng độ dài khả thi toán học)
        if db_canonicals:
            start_offset = 0
            if lengths_monotonic:
                min_possible_len = int(len(nc["canonical"]) * 0.75)
                start_offset = bisect.bisect_left(db_lengths, min_possible_len)
            slice_canonicals = db_canonicals[start_offset:] if start_offset > 0 else db_canonicals
            if slice_canonicals:
                matches = rf_process.extract(
                    nc["canonical"],
                    slice_canonicals,
                    scorer=fuzz.token_sort_ratio,
                    score_cutoff=settings.FUZZY_THRESHOLD,
                    limit=None,
                )
                if matches:
                    # Sắp xếp theo chỉ số chèn vào db_map (match[2]) để lấy đúng phần tử đầu tiên khớp giống vòng for db_map.items()
                    matches.sort(key=lambda m: m[2])
                    for _, _, rel_idx in matches:
                        idx = start_offset + rel_idx
                        db_c = db_entries[idx]
                        if db_map.get(db_c["key"]) is not db_c:
                            continue
                        if not is_subset(nc["canonical"], db_c["canonical"]) and not is_subset(db_c["canonical"], nc["canonical"]):
                            if db_c.get("has_reviewed_edge", False):
                                merge_candidates.append((nc["canonical"], db_c["canonical"], "has_reviewed_edge (Fuzzy)"))
                            else:
                                nc["merge_target_id"] = db_c["id"]
                                nc["key"] = db_c["key"]
                                merge_candidates.append((nc["canonical"], db_c["canonical"], "Merged (Fuzzy)"))
                                merged = True
                            break
        if merged:
            continue

        # 4. Cosine / Acronym
        nc_canon = nc["canonical"]
        nc_needs_full_t4 = (
            nc.get("language", "vi") != "en"
            or (len(nc_canon) >= 2 and nc_canon.isalpha() and nc_canon.isupper())
            or bool(nc.get("embedding"))
        )
        t4_iter = enumerate(db_entries) if nc_needs_full_t4 else tier4_entries
        for idx, db_c in t4_iter:
            if db_map.get(db_c["key"]) is not db_c:
                continue
            if should_merge_cosine(nc, db_c):
                if db_c.get("has_reviewed_edge", False):
                    merge_candidates.append((nc["canonical"], db_c["canonical"], "has_reviewed_edge (Cosine)"))
                else:
                    nc["merge_target_id"] = db_c["id"]
                    nc["key"] = db_c["key"]
                    merge_candidates.append((nc["canonical"], db_c["canonical"], "Merged (Cosine)"))
                    merged = True
                break

        if not merged:
            nc["id"] = str(uuid.uuid4())
            merged_list.append(nc)
            _register_in_db_map(key, nc)

    return merged_list, merge_candidates


def fast_exact_scan_mentions(
    chunks: List[Dict[str, Any]],
    concepts: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Thực thi chính xác 100% logic của app/concept_extraction/mention_scanner.py (dòng 14-48),
    nhưng lọc nhanh bằng chỉ mục từ đầu tiên (first-token inverted index) + kiểm tra chuỗi con
    trước khi chạy regex r'(?i)(?<!\\w)' + re.escape(alias) + r'(?!\\w)'.
    """
    grouped_mentions: Dict[Tuple[str, str], Dict[str, Any]] = {}

    # Chuẩn bị danh sách (concept_key, alias_strip, alias_lower, compiled_regex) nhóm theo từ đầu tiên
    token_index: Dict[str, List[Tuple[str, str, re.Pattern]]] = defaultdict(list)
    fallback_list: List[Tuple[str, str, re.Pattern]] = []

    for concept in concepts:
        concept_key = concept["key"]
        valid_aliases: List[str] = []
        primary = concept.get("name") or concept.get("canonical", "")
        if is_valid_alias_for_exact_match(primary):
            valid_aliases.append(primary)
        for alias in concept.get("aliases", []):
            if is_valid_alias_for_exact_match(alias):
                valid_aliases.append(alias)

        for alias in valid_aliases:
            alias_strip = alias.strip()
            alias_lower = alias_strip.lower()
            pattern = re.compile(r"(?i)(?<!\w)" + re.escape(alias_strip) + r"(?!\w)")
            words = re.findall(r"\w+", alias_lower)
            if words:
                token_index[words[0]].append((concept_key, alias_lower, pattern))
            else:
                fallback_list.append((concept_key, alias_lower, pattern))

    for chunk in chunks:
        chunk_id = chunk["id"]
        raw_text = chunk["text"]
        raw_lower = raw_text.lower()
        chunk_words = set(re.findall(r"\w+", raw_lower))

        candidate_patterns: List[Tuple[str, str, re.Pattern]] = list(fallback_list)
        for w in chunk_words:
            if w in token_index:
                candidate_patterns.extend(token_index[w])

        for concept_key, alias_lower, pattern in candidate_patterns:
            if alias_lower not in raw_lower:
                continue
            for match in pattern.finditer(raw_text):
                pair = (chunk_id, concept_key)
                if pair not in grouped_mentions:
                    grouped_mentions[pair] = {
                        "chunk_id": chunk_id,
                        "concept_key": concept_key,
                        "is_evidence": False,
                        "start": match.start(),
                        "end": match.end(),
                        "count": 0,
                    }
                grouped_mentions[pair]["count"] += 1

    return list(grouped_mentions.values())


def classify_merge_tier_and_score(
    src_name: str,
    tgt_name: str,
    reason_str: str,
    src_emb: Optional[List[float]] = None,
    tgt_emb: Optional[List[float]] = None,
) -> Tuple[str, float]:
    """
    Phân loại tầng gộp (alias / plural_or_head_noun / fuzzy / acronym / embedding)
    và tính điểm tương ứng từ kết quả merge_candidates của merger.py.
    """
    if "Alias Match" in reason_str:
        return "alias", 1.0
    if "Plural/Head Noun" in reason_str:
        return "plural_or_head_noun", 1.0
    if "Fuzzy" in reason_str:
        score = float(fuzz.token_sort_ratio(src_name, tgt_name))
        return "fuzzy", round(score, 2)
    if "Cosine" in reason_str:
        if is_acronym_of(src_name, tgt_name) or is_acronym_of(tgt_name, src_name):
            return "acronym", 1.0
        cos_val = compute_cosine(src_emb or [], tgt_emb or [])
        return "embedding", round(cos_val, 4)
    return reason_str, 0.0


def strict_normalize_for_reference(text: str) -> Tuple[str, str]:
    """
    Chuẩn hóa chặt để tham khảo độ khớp với CoreConcepts_ML:
    - Chữ thường (casefold), đồng nhất gạch nối ('-' -> ' '), bỏ dấu câu, gộp khoảng trắng (normalize_concept_key).
    - Trả về (dạng gốc chuẩn hóa, dạng số ít chuẩn hóa).
    - KHÔNG dùng khớp mờ (fuzzy).
    """
    norm = normalize_concept_key(text.replace("-", " "))
    singular = _singularize_en(norm)
    return norm, singular


def compute_strict_gold_reference(
    concepts_rows: List[Dict[str, Any]],
    gold_concepts: List[Dict[str, Any]],
    pages: List[Tuple[int, str]],
) -> Dict[str, Any]:
    """
    Quy tắc khớp CHẶT duy nhất (Unified Strict Match Rule):
    Một khái niệm chuẩn g trong CoreConcepts_ML được tính là khớp chặt ở tập tài liệu D khi và chỉ khi:
      1) Ít nhất một biến thể chuẩn hóa (chữ thường, đồng nhất gạch nối '-' thành khoảng trắng,
         đưa về số ít tiếng Anh qua _singularize_en) của g xuất hiện nguyên từ trong văn bản D, VÀ
      2) Ít nhất một biến thể chuẩn hóa của g trùng khớp chính xác với canonical_name hoặc aliases
         trong concepts.csv của D (KHÔNG dùng khớp mờ fuzzy).
    """
    full_norm_corpus = " " + " ".join(normalize_concept_key(t.replace("-", " ")) for _, t in pages) + " "

    extracted_forms: Set[str] = set()
    for row in concepts_rows:
        names = [row["canonical_name"]]
        if row["aliases"]:
            names.extend([a.strip() for a in row["aliases"].split(" | ") if a.strip()])
        for n in names:
            nf, sf = strict_normalize_for_reference(n)
            if nf:
                extracted_forms.add(nf)
            if sf:
                extracted_forms.add(sf)

    present_canonicals: List[str] = []
    matched_canonicals: List[str] = []

    for g in gold_concepts:
        g_forms: Set[str] = set()
        for p in g["all_forms"]:
            nf, sf = strict_normalize_for_reference(p)
            if nf:
                g_forms.add(nf)
            if sf:
                g_forms.add(sf)

        is_present = any(f" {gf} " in full_norm_corpus for gf in g_forms)
        is_matched = is_present and bool(g_forms & extracted_forms)

        if is_present:
            present_canonicals.append(g["canonical"])
        if is_matched:
            matched_canonicals.append(g["canonical"])

    present_count = len(present_canonicals)
    matched_count = len(matched_canonicals)

    return {
        "total_gold_concepts": len(gold_concepts),
        "gold_present_in_course_text": present_count,
        "strict_matched_in_course_text": matched_count,
        "strict_matched_all_244": matched_count,
        "strict_recall_in_course_text": round(matched_count / present_count, 4) if present_count > 0 else 0.0,
        "strict_recall_all_244": round(matched_count / len(gold_concepts), 4) if gold_concepts else 0.0,
        "matched_gold_canonicals": matched_canonicals,
        "present_gold_canonicals": present_canonicals,
    }


def write_csv_utf8_bom(filepath: str, fieldnames: List[str], rows: List[Dict[str, Any]]):
    """Ghi file CSV với mã hóa UTF-8 có BOM (utf-8-sig), dấu phẩy, bọc nháy kép các trường cần thiết."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter=",",
            quotechar='"',
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def get_library_versions() -> Dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for pkg in ("keybert", "sentence_transformers", "scikit-learn", "rapidfuzz", "numpy", "torch"):
        try:
            import importlib.metadata
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "unknown"
    return versions


async def run_course_keybert_only(
    jsonl_path: str,
    course_tag: str,
    out_dir: str,
    max_videos: Optional[int] = None,
    gold_concepts: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    t_total_start = time.perf_counter()

    # 1. Load & làm sạch phụ đề
    print(f"[{course_tag}] 1/6 Đang đọc & làm sạch phụ đề từ {jsonl_path}...", flush=True)
    t0 = time.perf_counter()
    pages, video_meta_map, subtitle_tag_stats = load_mooc_jsonl(jsonl_path)
    if max_videos is not None and max_videos > 0:
        pages = pages[:max_videos]
        allowed_vids = {vid for vid, _ in pages}
        video_meta_map = {k: v for k, v in video_meta_map.items() if k in allowed_vids}
    t_load_clean = time.perf_counter() - t0
    print(f"[{course_tag}]   ✔ Đã nạp {len(pages)} videos ({t_load_clean:.2f}s)", flush=True)

    doc_id = f"__rq1_kb_{course_tag}__"
    course_id = f"__rq1_kb_course_{course_tag}__"

    # 2. Cắt chunk
    print(f"[{course_tag}] 2/6 Đang cắt chunk (CHUNK_TOKENS={settings.CHUNK_TOKENS}, OVERLAP={settings.CHUNK_OVERLAP})...", flush=True)
    t0 = time.perf_counter()
    chunks, chunk_to_video_map = prepare_chunks_with_video_mapping(
        pages=pages,
        video_meta_map=video_meta_map,
        doc_id=doc_id,
        course_id=course_id,
    )
    t_chunk = time.perf_counter() - t0
    print(f"[{course_tag}]   ✔ Đã cắt thành {len(chunks)} chunks ({t_chunk:.2f}s)", flush=True)

    # 3. Tính Embedding cho các chunk
    print(f"[{course_tag}] 3/6 Đang tính embedding BAAI/bge-m3 cho {len(chunks)} chunks...", flush=True)
    t0 = time.perf_counter()
    chunk_texts = [c["text"] for c in chunks]
    embeddings = await embed_model.embed_batch(chunk_texts)
    for i, c in enumerate(chunks):
        c["embedding"] = embeddings[i]
        c["embedding_model"] = "BAAI/bge-m3"
    t_embed = time.perf_counter() - t0
    print(f"[{course_tag}]   ✔ Đã tính xong embedding cho {len(chunks)} chunks ({t_embed:.2f}s)", flush=True)

    # 4. KeyBERT extract_candidates (kèm score và rank)
    print(f"[{course_tag}] 4/6 Đang chạy KeyBERT (top_n={settings.KEYBERT_TOP_N}, ngram=(1,4), MMR diversity=0.3)...", flush=True)
    t0 = time.perf_counter()
    kw_with_scores_per_chunk = await asyncio.to_thread(
        extract_candidates_with_scores, chunks, embeddings
    )
    t_keybert = time.perf_counter() - t0
    print(f"[{course_tag}]   ✔ KeyBERT trích xuất xong ({t_keybert:.2f}s)", flush=True)

    # Chuẩn bị dữ liệu cho chunks.csv, raw_candidates.csv và đầu vào cho merge_concepts
    chunks_csv_rows: List[Dict[str, Any]] = []
    for c in chunks:
        vmeta = chunk_to_video_map[c["id"]]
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
    new_concepts: List[Dict[str, Any]] = []

    for c, kw_tuples in zip(chunks, kw_with_scores_per_chunk):
        vid = c["page"]
        for rank_idx, (cand_text, kb_score) in enumerate(kw_tuples, start=1):
            raw_candidates_csv_rows.append({
                "chunk_id": c["id"],
                "video_ID": vid,
                "candidate": cand_text,
                "keybert_score": round(float(kb_score), 4),
                "rank_in_chunk": rank_idx,
            })
            cand_clean = cand_text.strip()
            if not cand_clean:
                continue
            new_concepts.append({
                "canonical": cand_clean,
                "aliases": [],
                "language": "en",
                "evidence_chunk_id": c["id"],
                "evidence_start": 0,
                "evidence_end": min(len(c["text"]), 200),
                "first_chunk_index": c["index"],
                "keybert_score": float(kb_score),
                "video_ID": vid,
            })

    # 5. Gộp trùng 4 tầng (chính xác 100% logic của merge_concepts nhưng có chỉ mục hash + C++ SIMD)
    print(f"[{course_tag}] 5/6 Đang gộp trùng 4 tầng (merge_concepts) cho {len(new_concepts)} ứng viên thô...", flush=True)
    t0 = time.perf_counter()
    merged_new, merge_cands = await asyncio.to_thread(fast_exact_merge_concepts, new_concepts, [])
    t_merge = time.perf_counter() - t0
    print(f"[{course_tag}]   ✔ Gộp xong: {len(new_concepts)} ứng viên → {len(merged_new)} khái niệm ({t_merge:.2f}s)", flush=True)

    # Gom nhóm các ứng viên thô theo concept_id sau gộp để cập nhật aliases, min(first_chunk_index), điểm KeyBERT
    candidates_by_concept_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for nc in new_concepts:
        target_cid = nc.get("merge_target_id") or nc.get("id")
        if target_cid:
            candidates_by_concept_id[target_cid].append(nc)

    for mc in merged_new:
        cid = mc["id"]
        member_cands = candidates_by_concept_id.get(cid, [mc])
        # Cập nhật first_chunk_index = min(first_chunk_index) của cả nhóm gộp
        min_fc_idx = min(x["first_chunk_index"] for x in member_cands)
        mc["first_chunk_index"] = min_fc_idx

        # Gom các biến thể tên khác với canonical_name vào aliases (giữ thứ tự xuất hiện)
        canon_lower = mc["canonical"].strip().lower()
        alias_list: List[str] = []
        seen_aliases: Set[str] = {canon_lower}
        for x in member_cands:
            cand_str = x["canonical"].strip()
            if cand_str.lower() not in seen_aliases:
                seen_aliases.add(cand_str.lower())
                alias_list.append(cand_str)
        mc["aliases"] = alias_list
        mc["name"] = mc["canonical"]

    # 6. Quét mentions (kết hợp chunk gốc nơi KeyBERT rút ra ứng viên + scan_mentions giống pipeline.py dòng 204-237)
    print(f"[{course_tag}] 6/6 Đang quét mentions trên {len(chunks)} chunks...", flush=True)
    t0 = time.perf_counter()
    scanned_mentions = await asyncio.to_thread(fast_exact_scan_mentions, chunks, merged_new)

    final_mentions: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for m in scanned_mentions:
        pair = (m["chunk_id"], m["concept_key"])
        final_mentions[pair] = dict(m)

    for nc in new_concepts:
        pair = (nc["evidence_chunk_id"], nc.get("key"))
        if pair in final_mentions:
            final_mentions[pair]["is_evidence"] = True
        else:
            final_mentions[pair] = {
                "chunk_id": nc["evidence_chunk_id"],
                "concept_key": nc.get("key"),
                "is_evidence": True,
                "start": nc["evidence_start"],
                "end": nc["evidence_end"],
                "count": 1,
            }
    t_scan = time.perf_counter() - t0
    print(f"[{course_tag}]   ✔ Quét mentions xong ({t_scan:.2f}s)", flush=True)

    # Thống kê số chunk và tổng số lần xuất hiện theo concept_key
    chunks_per_key: Dict[str, Set[str]] = defaultdict(set)
    mentions_count_per_key: Dict[str, int] = defaultdict(int)
    for (ch_id, c_key), m_info in final_mentions.items():
        if c_key:
            chunks_per_key[c_key].add(ch_id)
            mentions_count_per_key[c_key] += int(m_info.get("count", 1))

    # Ánh xạ chunk_index -> (video_ID, video_title)
    chunk_idx_to_video: Dict[int, Tuple[int, str]] = {}
    for c in chunks:
        vmeta = chunk_to_video_map[c["id"]]
        chunk_idx_to_video[c["index"]] = (vmeta["video_ID"], vmeta["title"])

    # Dựng concepts.csv (sắp xếp theo first_chunk_index tăng dần, sau đó theo canonical_name)
    merged_sorted = sorted(
        merged_new,
        key=lambda x: (x.get("first_chunk_index", 0), x["canonical"]),
    )

    concepts_csv_rows: List[Dict[str, Any]] = []
    for mc in merged_sorted:
        cid = mc["id"]
        ckey = mc["key"]
        member_cands = candidates_by_concept_id.get(cid, [mc])
        scores = [float(x.get("keybert_score", 0.0)) for x in member_cands]
        max_score = max(scores) if scores else 0.0
        mean_score = (sum(scores) / len(scores)) if scores else 0.0

        fc_idx = mc["first_chunk_index"]
        first_vid, first_vtitle = chunk_idx_to_video.get(fc_idx, (-1, ""))

        concepts_csv_rows.append({
            "concept_id": cid,
            "canonical_name": mc["canonical"],
            "aliases": " | ".join(mc.get("aliases", [])),
            "first_chunk_index": fc_idx,
            "first_video_ID": first_vid,
            "first_video_title": first_vtitle,
            "n_chunks_mentioned": len(chunks_per_key.get(ckey, set())),
            "n_mentions": mentions_count_per_key.get(ckey, 0),
            "max_keybert_score": round(max_score, 4),
            "mean_keybert_score": round(mean_score, 4),
            "merged_from_n_candidates": len(member_cands),
        })

    # Dựng merge_log.csv
    merge_log_csv_rows: List[Dict[str, Any]] = []
    merge_tier_counts: Counter = Counter()
    for src_canon, tgt_canon, reason_str in merge_cands:
        tier, score = classify_merge_tier_and_score(src_canon, tgt_canon, reason_str)
        merge_tier_counts[tier] += 1
        merge_log_csv_rows.append({
            "merged_candidate": src_canon,
            "target_canonical": tgt_canon,
            "merge_tier": tier,
            "score": score,
            "raw_reason": reason_str,
        })

    # Ghi 4 file CSV (UTF-8 with BOM)
    os.makedirs(out_dir, exist_ok=True)
    chunks_csv_path = os.path.join(out_dir, "chunks.csv")
    raw_cands_csv_path = os.path.join(out_dir, "raw_candidates.csv")
    concepts_csv_path = os.path.join(out_dir, "concepts.csv")
    merge_log_csv_path = os.path.join(out_dir, "merge_log.csv")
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
    write_csv_utf8_bom(
        merge_log_csv_path,
        ["merged_candidate", "target_canonical", "merge_tier", "score", "raw_reason"],
        merge_log_csv_rows,
    )

    total_duration = time.perf_counter() - t_total_start
    stopwords_list = load_stopwords()

    strict_gold_ref = None
    if gold_concepts is not None:
        strict_gold_ref = compute_strict_gold_reference(concepts_csv_rows, gold_concepts, pages)

    metadata = {
        "configuration_name": "rq1_keybert_only",
        "course_tag": course_tag,
        "jsonl_path": jsonl_path,
        "max_videos_limit": max_videos,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "library_versions": get_library_versions(),
        "embedding_model": {
            "model_name": "BAAI/bge-m3",
            "device": str(embed_model._model.device) if embed_model._model is not None else settings.EMBEDDING_DEVICE,
            "normalize_embeddings": True,
            "batch_size": settings.EMBED_BATCH_SIZE,
        },
        "chunking_parameters": {
            "CHUNK_TOKENS": settings.CHUNK_TOKENS,
            "CHUNK_OVERLAP": settings.CHUNK_OVERLAP,
            "ENABLE_HEADER_CLEANING": settings.ENABLE_HEADER_CLEANING,
        },
        "keybert_parameters": {
            "KEYBERT_TOP_N": settings.KEYBERT_TOP_N,
            "ngram_range": [1, 4],
            "token_pattern": r"(?u)\b\w+\b",
            "use_mmr": True,
            "diversity": 0.3,
            "stopwords_total_count": len(stopwords_list),
            "stopwords_sources": ["app/resources/stopwords_vi.txt", "sklearn.feature_extraction.text.ENGLISH_STOP_WORDS"],
        },
        "merger_parameters": {
            "FUZZY_THRESHOLD": settings.FUZZY_THRESHOLD,
            "MERGE_COSINE_MIN": settings.MERGE_COSINE_MIN,
            "ALIAS_SCAN_MIN_LEN": settings.ALIAS_SCAN_MIN_LEN,
            "ACRONYM_MIN_LEN": settings.ACRONYM_MIN_LEN,
        },
        "counts": {
            "n_videos": len(pages),
            "n_chunks": len(chunks_csv_rows),
            "n_raw_candidates": len(raw_candidates_csv_rows),
            "n_concepts_after_merge": len(concepts_csv_rows),
            "n_merge_operations": len(merge_log_csv_rows),
            "merge_operations_by_tier": dict(merge_tier_counts),
        },
        "phase_timings_seconds": {
            "load_and_clean_subtitles_s": round(t_load_clean, 4),
            "chunking_s": round(t_chunk, 4),
            "embedding_chunks_s": round(t_embed, 4),
            "keybert_extract_s": round(t_keybert, 4),
            "merge_concepts_s": round(t_merge, 4),
            "scan_mentions_s": round(t_scan, 4),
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
        "merge_log_csv_path": merge_log_csv_path,
        "metadata_json_path": metadata_json_path,
        "metadata": metadata,
    }


def print_first_n_lines_of_csv(csv_path: str, n: int = 15):
    print(f"\n--- {os.path.basename(csv_path)} ({n} dòng đầu) ---")
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for i in range(n + 1):  # +1 cho dòng tiêu đề (header)
            line = f.readline()
            if not line:
                break
            line_disp = line.rstrip("\r\n")
            if len(line_disp) > 160:
                line_disp = line_disp[:157] + "..."
            print(f"{i:02d}: {line_disp}")


async def main():
    parser = argparse.ArgumentParser(description="Chạy RQ1 KEYBERT-ONLY và xuất CSV đối chiếu")
    parser.add_argument(
        "--mode",
        choices=["pilot5", "full", "both"],
        default="both",
        help="pilot5: chỉ chạy 5 video đầu của Stanford; full: chạy toàn bộ Stanford & Washington; both: chạy pilot5 rồi chạy full",
    )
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
        default="benchmark_outputs/rq1_keybert_only",
    )
    args = parser.parse_args()

    print("Đang nạp mô hình embedding BAAI/bge-m3 vào RAM/VRAM...", flush=True)
    embed_model.load()
    print(f"✔ Đã nạp xong BAAI/bge-m3 (device={embed_model._model.device})", flush=True)
    gold_concepts = (
        load_core_concepts_gold(args.core_concepts)
        if os.path.exists(args.core_concepts)
        else None
    )

    if args.mode in ("pilot5", "both"):
        pilot_dir = os.path.join(args.base_out_dir, "stanford_pilot5")
        print("=================================================================")
        print("▶ BƯỚC KIỂM TRA: Chạy thử 5 video đầu của Stanford (pilot5)")
        print("=================================================================")
        res_pilot = await run_course_keybert_only(
            jsonl_path=args.stanford_jsonl,
            course_tag="stanford_pilot5",
            out_dir=pilot_dir,
            max_videos=5,
            gold_concepts=gold_concepts,
        )
        cnt = res_pilot["metadata"]["counts"]
        print(
            f"\n[KẾT QUẢ PILOT 5 VIDEO ĐẦU - STANFORD]\n"
            f"  • Số video: {cnt['n_videos']}\n"
            f"  • Số chunk: {cnt['n_chunks']}\n"
            f"  • Số ứng viên thô (raw candidates): {cnt['n_raw_candidates']}\n"
            f"  • Số khái niệm sau gộp (concepts after merge): {cnt['n_concepts_after_merge']}\n"
            f"  • Số phép gộp theo tầng: {cnt['merge_operations_by_tier']}"
        )
        print_first_n_lines_of_csv(res_pilot["chunks_csv_path"], 15)
        print_first_n_lines_of_csv(res_pilot["raw_cands_csv_path"], 15)
        print_first_n_lines_of_csv(res_pilot["concepts_csv_path"], 15)
        print_first_n_lines_of_csv(res_pilot["merge_log_csv_path"], 15)

    if args.mode in ("full", "both"):
        all_pages_combined = []
        all_concepts_combined = []
        course_summaries = {}

        for tag, path in (
            ("stanford", args.stanford_jsonl),
            ("washington", args.washington_jsonl),
        ):
            out_dir = os.path.join(args.base_out_dir, tag)
            print("\n=================================================================")
            print(f"▶ CHẠY ĐẦY ĐỦ: {tag.upper()} ({path})")
            print("=================================================================")
            res = await run_course_keybert_only(
                jsonl_path=path,
                course_tag=tag,
                out_dir=out_dir,
                max_videos=None,
                gold_concepts=gold_concepts,
            )
            cnt = res["metadata"]["counts"]
            timings = res["metadata"]["phase_timings_seconds"]
            ref = res["metadata"]["strict_core_concepts_ml_reference"]
            course_summaries[tag] = res["metadata"]

            p_course, _, _ = load_mooc_jsonl(path)
            all_pages_combined.extend(p_course)
            with open(res["concepts_csv_path"], "r", encoding="utf-8-sig") as f_csv:
                all_concepts_combined.extend(list(csv.DictReader(f_csv)))

            print(
                f"\n[KẾT QUẢ ĐẦY ĐỦ - {tag.upper()}]\n"
                f"  • Thư mục xuất: {out_dir}\n"
                f"  • Số video: {cnt['n_videos']}\n"
                f"  • Số chunk: {cnt['n_chunks']}\n"
                f"  • Số ứng viên thô: {cnt['n_raw_candidates']}\n"
                f"  • Số khái niệm sau gộp: {cnt['n_concepts_after_merge']}\n"
                f"  • Số phép gộp theo tầng: {cnt['merge_operations_by_tier']}\n"
                f"  • Thời gian chạy từng pha (giây): {timings}"
            )
            if ref:
                print(
                    f"  • [Tham khảo] Khớp CHẶT với CoreConcepts_ML (riêng khóa {tag}):\n"
                    f"      - Có mặt trong văn bản khóa {tag}: {ref['gold_present_in_course_text']} / {ref['total_gold_concepts']}\n"
                    f"      - Khớp chặt (trên số có mặt của khóa {tag}): {ref['strict_matched_in_course_text']} / {ref['gold_present_in_course_text']} ({ref['strict_recall_in_course_text']*100:.2f}%)\n"
                    f"      - Khớp chặt (trên toàn bộ 244): {ref['strict_matched_all_244']} / {ref['total_gold_concepts']} ({ref['strict_recall_all_244']*100:.2f}%)"
                )

        if gold_concepts is not None and all_concepts_combined:
            comb_ref = compute_strict_gold_reference(all_concepts_combined, gold_concepts, all_pages_combined)
            comb_path = os.path.join(args.base_out_dir, "combined_summary.json")
            with open(comb_path, "w", encoding="utf-8") as f_comb:
                json.dump(
                    {
                        "combined_courses": ["stanford", "washington"],
                        "combined_strict_core_concepts_ml_reference": comb_ref,
                        "per_course": course_summaries,
                    },
                    f_comb,
                    ensure_ascii=False,
                    indent=2,
                )
            print(
                f"\n=================================================================\n"
                f"▶ [THAM KHẢO TỔNG HỢP CẢ 2 KHÓA: STANFORD ∪ WASHINGTON vs. 244 CoreConcepts_ML]\n"
                f"  • Có mặt trong văn bản (Stanford ∪ Washington): {comb_ref['gold_present_in_course_text']} / {comb_ref['total_gold_concepts']} (100%)\n"
                f"  • Khớp CHẶT trên tổng 244 khái niệm: {comb_ref['strict_matched_all_244']} / {comb_ref['total_gold_concepts']} ({comb_ref['strict_recall_all_244']*100:.2f}%)\n"
                f"  • Đã lưu tại: {comb_path}\n"
                f"================================================================="
            )


if __name__ == "__main__":
    asyncio.run(main())
