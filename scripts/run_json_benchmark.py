import argparse
import asyncio
from collections import Counter
import csv
import hashlib
import json
import logging
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from rapidfuzz import fuzz

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings
from app.core.embedding import embed_model
from app.core.llm import llm_telemetry
from app.core.text_utils import normalize_concept_key, normalize_text_unaccent
from app.db.neo4j_client import neo4j_client
from app.db.repo import get_course_concepts, save_ingestion_transaction
from app.ingestion.chunker import chunk_document
from app.ingestion.cleaner import clean_text, remove_repeating_headers_footers
from app.concept_extraction.candidates import extract_candidates
from app.concept_extraction.llm_filter import process_chunk_group, PROMPT_VERSION as EXTRACT_PROMPT_VERSION
from app.concept_extraction.merger import merge_concepts
from app.concept_extraction.mention_scanner import scan_mentions
from app.prerequisite.candidate_pairs import build_candidate_pairs
from app.prerequisite.llm_judge import judge_prerequisites, PROMPT_VERSION as PREREQ_PROMPT_VERSION
from app.prerequisite.rule_signals import evaluate_rule_signals
from app.prerequisite.fusion import fuse_scores
from app.prerequisite.graph_cleaner import clean_graph_cycles
from app.prerequisite.pipeline import get_concept_evidence, save_prerequisite_edges

logger = logging.getLogger("json_benchmark")

# Bắt mọi thẻ phụ đề dạng [...] ngắn (tối đa 40 ký tự, không chứa xuống dòng) và ký hiệu đổi người nói ">>"
SUBTITLE_BRACKET_RE = re.compile(r"\[[^\[\]\n]{1,40}\]")
SPEAKER_CHANGE_RE = re.compile(r">>+")


def clean_subtitle_noise(raw_text: str, tag_counter: Counter) -> str:
    """
    Làm sạch phụ đề TRƯỚC khi cắt chunk:
    - Bỏ mọi đoạn [ ... ] ngắn (ví dụ [MUSIC], [LAUGH], [BLANK AUDIO], [SOUND], [XX]).
    - Bỏ ký hiệu ">>" đổi người nói.
    - Ghi nhận thống kê từng loại thẻ bị xóa vào tag_counter.
    """
    def _replace_bracket(match: re.Match) -> str:
        tag = match.group(0).strip().upper()
        tag = re.sub(r"\s+", " ", tag)
        tag_counter[tag] += 1
        return " "

    def _replace_speaker(match: re.Match) -> str:
        tag_counter[">>"] += 1
        return " "

    cleaned = SUBTITLE_BRACKET_RE.sub(_replace_bracket, raw_text)
    cleaned = SPEAKER_CHANGE_RE.sub(_replace_speaker, cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def load_mooc_jsonl(jsonl_path: str) -> Tuple[List[Tuple[int, str]], Dict[int, Dict[str, Any]], Dict[str, int]]:
    """
    Đọc file JSON Lines của khóa học MOOC (Stanford / Washington):
    1. Đọc từng dòng bằng json.loads.
    2. Báo lỗi rõ số dòng khi thiếu 'text' hoặc 'video_ID'.
    3. Bỏ qua trường 'tagged', KHÔNG có tham số lọc course_id (mỗi file là một khóa).
    4. Làm sạch phụ đề trước khi cắt chunk và thống kê các thẻ bị xóa.
    5. KHÔNG chèn title vào text; lưu ánh xạ video_ID -> {video_ID, title, course_id, category}.
    6. Sắp xếp theo thứ tự video_ID (int) tăng dần.
    """
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"Không tìm thấy file JSONL: {jsonl_path}")

    tag_counter: Counter = Counter()
    video_records: List[Dict[str, Any]] = []
    video_meta_map: Dict[int, Dict[str, Any]] = {}

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Lỗi cú pháp JSON tại dòng {line_no} trong file {jsonl_path}: {e}") from e

            if not isinstance(obj, dict):
                raise ValueError(f"Dòng {line_no} trong file {jsonl_path} không phải là JSON object.")

            missing_fields = [k for k in ("video_ID", "text") if k not in obj or obj[k] is None]
            if missing_fields:
                raise KeyError(
                    f"Dòng {line_no} trong file {jsonl_path} thiếu trường bắt buộc: {missing_fields}. "
                    f"Các trường hiện có: {list(obj.keys())}"
                )

            try:
                vid = int(obj["video_ID"])
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Dòng {line_no} trong file {jsonl_path} có video_ID không phải kiểu int hợp lệ: {obj['video_ID']!r}"
                ) from e

            raw_text = str(obj["text"])
            cleaned_sub = clean_subtitle_noise(raw_text, tag_counter)

            title = str(obj.get("title", "")).strip()
            video_meta_map[vid] = {
                "video_ID": vid,
                "title": title,
                "source_course_id": obj.get("course_id"),
                "category": obj.get("category", []),
                "line_no": line_no,
            }

            if cleaned_sub:
                video_records.append((vid, cleaned_sub))

    # Sắp xếp các video theo thứ tự video_ID tăng dần
    video_records.sort(key=lambda item: item[0])

    return video_records, video_meta_map, dict(tag_counter.most_common())


def prepare_chunks_with_video_mapping(
    pages: List[Tuple[int, str]],
    video_meta_map: Dict[int, Dict[str, Any]],
    doc_id: str,
    course_id: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Chạy clean_text + chunk_document của pipeline hiện có:
    - Mỗi video là một 'trang' với page_num = video_ID.
    - Tạo bảng ánh xạ chunk_id -> {video_ID, title, chunk_index, char_start, char_end}.
    """
    cleaned_pages = [(vid, clean_text(text)) for vid, text in pages]
    cleaned_pages = remove_repeating_headers_footers(cleaned_pages)
    chunks = chunk_document(cleaned_pages, doc_id, course_id)

    chunk_to_video_map: Dict[str, Dict[str, Any]] = {}
    for c in chunks:
        c["text_unaccent"] = normalize_text_unaccent(c["text"])
        vid = c["page"]
        meta = video_meta_map.get(vid, {})
        chunk_to_video_map[c["id"]] = {
            "chunk_id": c["id"],
            "chunk_index": c["index"],
            "video_ID": vid,
            "title": meta.get("title", ""),
            "char_start": c["char_start"],
            "char_end": c["char_end"],
        }

    return chunks, chunk_to_video_map


def load_core_concepts_gold(filepath: str) -> List[Dict[str, Any]]:
    """
    Đọc file CoreConcepts_ML (244 khái niệm, tên phụ phân cách bằng '::;').
    Trả về danh sách:
      [{"gold_id": int, "canonical": str, "aliases": List[str], "norm_variants": Set[str]}]
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Không tìm thấy file CoreConcepts_ML: {filepath}")

    gold_concepts = []
    with open(filepath, "r", encoding="utf-8") as f:
        for idx, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split("::;") if p.strip()]
            if not parts:
                continue
            norm_variants = {normalize_concept_key(p) for p in parts if normalize_concept_key(p)}
            gold_concepts.append({
                "gold_id": idx,
                "canonical": parts[0],
                "aliases": parts[1:],
                "all_forms": parts,
                "norm_variants": norm_variants,
            })
    return gold_concepts


def load_labeled_edges_gold(filepath: str) -> List[Dict[str, str]]:
    """
    Đọc file ML_LabeledFile chứa các cặp (A, B, label) với label thuộc {'-', '-1', '1-'}.
    Hỗ trợ các định dạng phân cách phổ biến: tab, '::;', phẩy, hoặc khoảng trắng ở cột cuối.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Không tìm thấy file ML_LabeledFile: {filepath}")

    labeled_pairs = []
    valid_labels = {"-", "-1", "1-", "0", "1", "-1.0", "1.0"}

    with open(filepath, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = None
            if "\t" in line:
                parts = [p.strip() for p in line.split("\t") if p.strip()]
            elif "::;" in line:
                parts = [p.strip() for p in line.split("::;")]
            elif "," in line:
                parts = [p.strip() for p in line.rsplit(",", 2)]

            if not parts or len(parts) < 3:
                # Dự phòng tách nhãn ở token cuối cùng
                m = re.match(r"^(.*?)\s+(-1|1-|-)\s*$", line)
                if m:
                    rest, lbl = m.group(1), m.group(2)
                    sub = re.split(r"\t|::;|,|  +", rest)
                    sub = [s.strip() for s in sub if s.strip()]
                    if len(sub) >= 2:
                        parts = [sub[0], sub[1], lbl]

            if not parts or len(parts) < 3:
                raise ValueError(
                    f"Không thể phân tách cặp (A, B, label) tại dòng {line_no} trong {filepath}: {line!r}"
                )

            concept_a, concept_b, label = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if label not in valid_labels:
                # Bỏ qua dòng tiêu đề nếu có (ví dụ: ConceptA, ConceptB, Label)
                if line_no == 1:
                    continue
                raise ValueError(
                    f"Nhãn không hợp lệ {label!r} tại dòng {line_no} trong {filepath}"
                )

            labeled_pairs.append({
                "line_no": line_no,
                "a": concept_a,
                "b": concept_b,
                "norm_a": normalize_concept_key(concept_a),
                "norm_b": normalize_concept_key(concept_b),
                "label": label,
            })

    return labeled_pairs


def _singularize_en(norm_str: str) -> str:
    words = norm_str.split()
    if not words:
        return norm_str
    last = words[-1]
    exceptions = {"class", "analysis", "process", "series", "species", "status", "alias", "mass", "gas", "loss", "bayes"}
    if last not in exceptions and len(last) > 3:
        if last.endswith("ies") and len(last) > 4:
            words[-1] = last[:-3] + "y"
        elif last.endswith("es") and last[-3:-2] in {"s", "x", "z"}:
            words[-1] = last[:-2]
        elif last.endswith("s") and not last.endswith("ss"):
            words[-1] = last[:-1]
    return " ".join(words)


def evaluate_concept_coverage(
    extracted_concepts: List[Dict[str, Any]],
    gold_concepts: List[Dict[str, Any]],
    pages: List[Tuple[int, str]],
) -> Dict[str, Any]:
    """
    Đo độ phủ khái niệm (Concept Recall) so với CoreConcepts_ML:
    - Xác định khái niệm chuẩn nào thực sự có mặt trong văn bản của khóa học.
    - Đo 2 mức:
      1. Khớp chặt (Strict): trùng normalize_concept_key (hoặc dạng số ít tương đương) với bất kỳ tên/alias nào của gold.
      2. Khớp lỏng (Relaxed): khớp chặt HOẶC fuzz.token_sort_ratio >= 85 trên key chuẩn hóa.
    - KHÔNG tính Precision hay Hallucination Rate từ CoreConcepts_ML.
    """
    full_norm_corpus = " " + " ".join(normalize_concept_key(text) for _, text in pages) + " "

    # Tập các dạng chuẩn hóa của khái niệm do pipeline trích xuất
    extracted_norm_set: Set[str] = set()
    extracted_singular_set: Set[str] = set()
    for c in extracted_concepts:
        names = [c.get("canonical") or c.get("name") or ""] + list(c.get("aliases") or [])
        for n in names:
            nk = normalize_concept_key(n)
            if nk:
                extracted_norm_set.add(nk)
                extracted_singular_set.add(_singularize_en(nk))

    extracted_norm_list = sorted(extracted_norm_set)

    present_gold_ids: List[int] = []
    strict_matched_in_text: List[str] = []
    relaxed_matched_in_text: List[str] = []
    missed_in_text: List[str] = []

    strict_matched_all: int = 0
    relaxed_matched_all: int = 0

    for g in gold_concepts:
        variants = g["norm_variants"]
        singular_variants = {_singularize_en(v) for v in variants}
        all_var_forms = variants | singular_variants

        # Kiểm tra sự xuất hiện trong văn bản khóa học
        is_present = False
        for v in all_var_forms:
            if f" {v} " in full_norm_corpus:
                is_present = True
                break

        # 1. Kiểm tra khớp chặt (Strict match)
        is_strict = bool(
            (variants & extracted_norm_set)
            or (singular_variants & extracted_singular_set)
        )

        # 2. Kiểm tra khớp lỏng (Relaxed match: Strict hoặc token_sort_ratio >= 85)
        is_relaxed = is_strict
        if not is_relaxed and extracted_norm_list:
            for v in variants:
                if len(v) < 3:
                    continue
                for ext_k in extracted_norm_list:
                    if len(ext_k) < 3:
                        continue
                    if fuzz.token_sort_ratio(v, ext_k) >= 85:
                        is_relaxed = True
                        break
                if is_relaxed:
                    break

        if is_strict:
            strict_matched_all += 1
        if is_relaxed:
            relaxed_matched_all += 1

        if is_present:
            present_gold_ids.append(g["gold_id"])
            if is_strict:
                strict_matched_in_text.append(g["canonical"])
            if is_relaxed:
                relaxed_matched_in_text.append(g["canonical"])
            else:
                missed_in_text.append(g["canonical"])

    num_present = len(present_gold_ids)
    num_total_gold = len(gold_concepts)

    return {
        "total_gold_concepts": num_total_gold,
        "gold_concepts_present_in_text": num_present,
        "extracted_unique_concepts": len(extracted_concepts),
        "strict_hits_in_text": len(strict_matched_in_text),
        "strict_recall_in_text": (len(strict_matched_in_text) / num_present) if num_present > 0 else 0.0,
        "strict_recall_all_244": (len(strict_matched_in_text) / num_total_gold) if num_total_gold > 0 else 0.0,
        "relaxed_hits_in_text": len(relaxed_matched_in_text),
        "relaxed_recall_in_text": (len(relaxed_matched_in_text) / num_present) if num_present > 0 else 0.0,
        "relaxed_recall_all_244": (len(relaxed_matched_in_text) / num_total_gold) if num_total_gold > 0 else 0.0,
        "strict_matched_list": sorted(strict_matched_in_text),
        "sample_missed_in_text": missed_in_text[:30],
    }


def _map_gold_concept_to_extracted_ids(
    gold_norm_variants: Set[str],
    extracted_concepts: List[Dict[str, Any]],
    relaxed: bool = True,
) -> Set[str]:
    """Ánh xạ một khái niệm trong tập nhãn sang các ID khái niệm tương ứng trong đồ thị đã trích xuất."""
    matched_ids: Set[str] = set()
    gold_singular = {_singularize_en(v) for v in gold_norm_variants}

    for c in extracted_concepts:
        cid = c["id"]
        names = [c.get("name") or c.get("canonical") or ""] + list(c.get("aliases") or [])
        c_norms = {normalize_concept_key(n) for n in names if normalize_concept_key(n)}
        c_singulars = {_singularize_en(k) for k in c_norms}

        if (gold_norm_variants & c_norms) or (gold_singular & c_singulars):
            matched_ids.add(cid)
            continue

        if relaxed:
            for gv in gold_norm_variants:
                if len(gv) < 3:
                    continue
                if any(len(ck) >= 3 and fuzz.token_sort_ratio(gv, ck) >= 85 for ck in c_norms):
                    matched_ids.add(cid)
                    break

    return matched_ids


def evaluate_prerequisite_edges(
    labeled_pairs: List[Dict[str, str]],
    gold_concepts: List[Dict[str, Any]],
    extracted_concepts: List[Dict[str, Any]],
    candidates_dict: Dict[str, List[Dict[str, Any]]],
    proposed_edges: List[Dict[str, Any]],
    surviving_edges: List[Dict[str, Any]],
    minus1_meaning: str = "A_to_B",
) -> Dict[str, Any]:
    """
    Đánh giá Candidate Recall và Edge Precision/Recall/F1 CHỈ trên các cặp có nhãn trong ML_LabeledFile:
    - minus1_meaning = "A_to_B": nhãn "-1" là A -> B (A là tiên quyết của B), "1-" là B -> A.
    - minus1_meaning = "B_to_A": nhãn "-1" là B -> A, "1-" là A -> B.
    """
    # Tạo bảng tra từ bất kỳ biến thể tên nào trong CoreConcepts_ML -> toàn bộ tập biến thể của khái niệm đó
    variant_to_group: Dict[str, Set[str]] = {}
    for g in gold_concepts:
        for v in g["norm_variants"]:
            variant_to_group[v] = g["norm_variants"]
            variant_to_group[_singularize_en(v)] = g["norm_variants"]

    # Tập các cặp có hướng (src_id, tgt_id) trong tập ứng viên, tập đề xuất (Pre-DAG) và tập cuối (Post-DAG)
    candidate_dir_pairs: Set[Tuple[str, str]] = set()
    for tgt_id, cands in candidates_dict.items():
        for cand in cands:
            candidate_dir_pairs.add((cand["id"], tgt_id))

    proposed_dir_pairs: Set[Tuple[str, str]] = {
        (e["source_id"], e["target_id"]) for e in proposed_edges
    }
    surviving_dir_pairs: Set[Tuple[str, str]] = {
        (e["source_id"], e["target_id"]) for e in surviving_edges
    }

    total_labeled_rows = len(labeled_pairs)
    total_positive_in_file = sum(1 for row in labeled_pairs if row["label"] in {"-1", "1-"})

    mapped_labeled_rows = 0
    mapped_positive_pairs = 0

    cand_hits = 0
    pre_tp = pre_fp = pre_fn = 0
    post_tp = post_fp = post_fn = 0

    for row in labeled_pairs:
        na, nb, lbl = row["norm_a"], row["norm_b"], row["label"]
        group_a = variant_to_group.get(na) or variant_to_group.get(_singularize_en(na)) or {na}
        group_b = variant_to_group.get(nb) or variant_to_group.get(_singularize_en(nb)) or {nb}

        ids_a = _map_gold_concept_to_extracted_ids(group_a, extracted_concepts, relaxed=True)
        ids_b = _map_gold_concept_to_extracted_ids(group_b, extracted_concepts, relaxed=True)

        # Nếu cả A và B đều được trích xuất trong đồ thị của khóa học
        if not ids_a or not ids_b or (ids_a == ids_b):
            continue

        mapped_labeled_rows += 1

        # Xác định nhãn thực tế cho 2 chiều (A -> B) và (B -> A)
        if lbl == "-":
            gold_ab, gold_ba = False, False
        elif lbl == "-1":
            if minus1_meaning == "A_to_B":
                gold_ab, gold_ba = True, False
            else:
                gold_ab, gold_ba = False, True
        elif lbl == "1-":
            if minus1_meaning == "A_to_B":
                gold_ab, gold_ba = False, True
            else:
                gold_ab, gold_ba = True, False
        else:
            gold_ab, gold_ba = False, False

        # Kiểm tra hệ thống có dự đoán cạnh giữa bất kỳ đại diện nào của A và B không
        def _has_edge(edge_set: Set[Tuple[str, str]], src_set: Set[str], tgt_set: Set[str]) -> bool:
            return any((u, v) in edge_set for u in src_set for v in tgt_set if u != v)

        cand_ab = _has_edge(candidate_dir_pairs, ids_a, ids_b)
        cand_ba = _has_edge(candidate_dir_pairs, ids_b, ids_a)

        pre_ab = _has_edge(proposed_dir_pairs, ids_a, ids_b)
        pre_ba = _has_edge(proposed_dir_pairs, ids_b, ids_a)

        post_ab = _has_edge(surviving_dir_pairs, ids_a, ids_b)
        post_ba = _has_edge(surviving_dir_pairs, ids_b, ids_a)

        for is_gold_pos, is_cand, is_pre, is_post in (
            (gold_ab, cand_ab, pre_ab, post_ab),
            (gold_ba, cand_ba, pre_ba, post_ba),
        ):
            if is_gold_pos:
                mapped_positive_pairs += 1
                if is_cand:
                    cand_hits += 1
                if is_pre:
                    pre_tp += 1
                else:
                    pre_fn += 1
                if is_post:
                    post_tp += 1
                else:
                    post_fn += 1
            else:
                if is_pre:
                    pre_fp += 1
                if is_post:
                    post_fp += 1

    def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    return {
        "minus1_meaning": minus1_meaning,
        "total_labeled_rows_in_file": total_labeled_rows,
        "total_positive_edges_in_file": total_positive_in_file,
        "mapped_labeled_rows_in_course": mapped_labeled_rows,
        "mapped_positive_edges_in_course": mapped_positive_pairs,
        "candidate_recall_on_mapped": (cand_hits / mapped_positive_pairs) if mapped_positive_pairs > 0 else 0.0,
        "candidate_recall_on_all_file_positives": (cand_hits / total_positive_in_file) if total_positive_in_file > 0 else 0.0,
        "candidate_hits": cand_hits,
        "pre_dag_metrics_on_mapped": _prf(pre_tp, pre_fp, pre_fn),
        "post_dag_metrics_on_mapped": _prf(post_tp, post_fp, post_fn),
    }


async def cleanup_benchmark_course(course_id: str):
    """Xóa sạch toàn bộ dữ liệu của course_id benchmark trong Neo4j (không đụng course thật)."""
    if not course_id.startswith("__bench_"):
        raise ValueError(f"Từ chối xóa course_id không có tiền tố '__bench_': {course_id}")
    query = """
    MATCH (n {course_id: $course_id})
    DETACH DELETE n
    WITH count(*) AS _dummy
    OPTIONAL MATCH (c:Course {id: $course_id})
    DETACH DELETE c
    """
    async with neo4j_client.driver.session() as session:
        await session.run(query, course_id=course_id)


async def run_single_configuration(
    mode: str,
    course_id: str,
    doc_id: str,
    pages: List[Tuple[int, str]],
    chunks: List[Dict[str, Any]],
    embeddings: List[List[float]],
    gold_concepts: Optional[List[Dict[str, Any]]],
    labeled_pairs: Optional[List[Dict[str, str]]],
    run_prereq: bool = True,
    seed: int = 42,
    minus1_meaning: str = "A_to_B",
) -> Dict[str, Any]:
    """
    Thực thi 1 cấu hình thí nghiệm:
      - mode = 'keybert_only': Chỉ dùng KeyBERT + Merger (không gọi LLM ở bước trích xuất).
      - mode = 'llm_only': Gọi LLM với danh sách gợi ý HINTS rỗng + Verbatim Gate + Merger.
      - mode = 'full': KeyBERT HINTS + LLM + Verbatim Gate + Merger.
    """
    random.seed(seed)
    np.random.seed(seed)

    t_start = time.perf_counter()
    llm_telemetry.clear()

    # Dọn dữ liệu cũ của course_id benchmark và khởi tạo node Course, Document (nếu Neo4j khả dụng)
    db_available = getattr(neo4j_client, "driver", None) is not None
    if db_available:
        try:
            await cleanup_benchmark_course(course_id)
            async with neo4j_client.driver.session() as session:
                await session.run(
                    "MERGE (c:Course {id: $course_id}) SET c.owner_id = '__benchmark__', c.version = 0 "
                    "MERGE (d:Document {id: $doc_id, course_id: $course_id}) SET d.status = 'PROCESSING', d.seq = 1",
                    course_id=course_id,
                    doc_id=doc_id,
                )
        except Exception as db_err:
            if not run_prereq:
                print(f"[CẢNH BÁO] Không kết nối được Neo4j ({db_err}), tiếp tục chạy Concept Extraction offline...")
                db_available = False
            else:
                raise

    total_returned = 0
    total_dropped_no_ev = 0
    total_dropped_fmt = 0
    dropped_concepts: List[Dict[str, Any]] = []
    new_concepts: List[Dict[str, Any]] = []

    t_extract_start = time.perf_counter()

    if mode == "keybert_only":
        kb_cands = await asyncio.to_thread(extract_candidates, chunks, embeddings)
        for ch, cands in zip(chunks, kb_cands):
            for kw in cands:
                kw_clean = kw.strip()
                if not kw_clean:
                    continue
                total_returned += 1
                new_concepts.append({
                    "canonical": kw_clean,
                    "aliases": [],
                    "language": "en",
                    "evidence_chunk_id": ch["id"],
                    "evidence_start": 0,
                    "evidence_end": min(len(ch["text"]), 200),
                    "first_chunk_index": ch["index"],
                })
    elif mode in ("llm_only", "full"):
        if mode == "full":
            print(f"[{mode}] Đang trích xuất ứng viên KeyBERT (top_n={settings.KEYBERT_TOP_N}, MMR=0.3)...")
            kb_cands = await asyncio.to_thread(extract_candidates, chunks, embeddings)
        else:
            kb_cands = [[] for _ in chunks]

        total_groups = max(1, len(range(0, len(chunks), settings.CHUNKS_PER_LLM_CALL)))
        completed_groups = 0
        print(f"[{mode}] Đang gọi LLM ({settings.MODEL_MAIN}) cho {len(chunks)} chunks ({total_groups} nhóm, mỗi nhóm {settings.CHUNKS_PER_LLM_CALL} chunks)...")

        async def _run_group(idx: int, g_chunks: List[Dict[str, Any]], g_cands: List[List[str]]):
            nonlocal completed_groups
            res = await process_chunk_group(idx, g_chunks, g_cands)
            completed_groups += 1
            if completed_groups % 10 == 0 or completed_groups == total_groups:
                print(f"  [{mode}] Tiến độ LLM Filter: {completed_groups}/{total_groups} nhóm hoàn tất", flush=True)
            return res

        tasks = []
        for i in range(0, len(chunks), settings.CHUNKS_PER_LLM_CALL):
            g_chunks = chunks[i : i + settings.CHUNKS_PER_LLM_CALL]
            g_cands = kb_cands[i : i + settings.CHUNKS_PER_LLM_CALL]
            tasks.append(_run_group(i, g_chunks, g_cands))

        group_results = await asyncio.gather(*tasks)
        for concepts_grp, stats in group_results:
            new_concepts.extend(concepts_grp)
            total_returned += stats["total_returned"]
            total_dropped_no_ev += stats["dropped_no_evidence"]
            total_dropped_fmt += stats["dropped_format"]
            dropped_concepts.extend(stats.get("dropped_list", []))
    else:
        raise ValueError(f"Mode không hợp lệ: {mode}")

    # Gộp trùng bằng merger.py của hệ thống
    print(f"[{mode}] Đang gộp khái niệm (4-tier Merger) cho {len(new_concepts)} khái niệm hợp lệ...")
    merged_new, merge_cands = await asyncio.to_thread(merge_concepts, new_concepts, [])
    print(f"[{mode}] Gộp xong: {len(new_concepts)} -> {len(merged_new)} khái niệm duy nhất.")

    # Tính order và embedding cho các concept sau khi gộp
    concept_texts_to_embed = []
    for nc in merged_new:
        fc_index = nc.get("first_chunk_index", 0)
        nc["order"] = 1 * 100000 + fc_index
        aliases = nc.get("aliases", [])[: settings.CONCEPT_EMBED_MAX_ALIASES]
        emb_str = nc["canonical"]
        if aliases:
            emb_str += "; " + "; ".join(aliases)
        concept_texts_to_embed.append(emb_str)

    if concept_texts_to_embed:
        c_embs = await embed_model.embed_batch(concept_texts_to_embed)
        for i, nc in enumerate(merged_new):
            nc["embedding"] = c_embs[i]
            nc["embedding_model"] = "BAAI/bge-m3"

    # Tạo MENTIONS và lưu vào Neo4j
    mentions = []
    for nc in new_concepts:
        mentions.append({
            "chunk_id": nc["evidence_chunk_id"],
            "concept_key": nc.get("key"),
            "is_evidence": True,
            "start": nc["evidence_start"],
            "end": nc["evidence_end"],
        })

    scanned_mentions = await asyncio.to_thread(scan_mentions, chunks, merged_new)
    final_mentions = {}
    for m in scanned_mentions:
        final_mentions[(m["chunk_id"], m["concept_key"])] = m
    for m in mentions:
        pair = (m["chunk_id"], m["concept_key"])
        if pair in final_mentions:
            final_mentions[pair]["is_evidence"] = True
            final_mentions[pair]["start"] = m["start"]
            final_mentions[pair]["end"] = m["end"]
        else:
            m["count"] = 1
            final_mentions[pair] = m
    mentions_list = list(final_mentions.values())

    for c in merged_new:
        if "canonical" in c:
            c["name"] = c["canonical"]

    if db_available:
        await save_ingestion_transaction(
            doc_id=doc_id,
            course_id=course_id,
            chunks=chunks,
            concepts=merged_new,
            mentions=mentions_list,
        )

    extract_duration_s = time.perf_counter() - t_extract_start
    extract_telemetry = list(llm_telemetry)
    llm_telemetry.clear()

    # Đo độ phủ khái niệm so với CoreConcepts_ML
    concept_eval = None
    if gold_concepts is not None:
        concept_eval = evaluate_concept_coverage(merged_new, gold_concepts, pages)

    # Chạy bước Tiên quyết (nếu bật)
    prereq_eval_primary = None
    prereq_eval_reversed = None
    prereq_stats = None
    proposed_edges: List[Dict[str, Any]] = []
    surviving_edges: List[Dict[str, Any]] = []
    cut_edges: List[Tuple[str, str]] = []

    if run_prereq and merged_new:
        t_prereq_start = time.perf_counter()
        candidates_dict = await build_candidate_pairs(course_id)
        evidence_dict = await get_concept_evidence(course_id)
        concept_map = {c["id"]: c for c in merged_new}

        async def _score_target(tgt_id: str, cands: List[Dict[str, Any]]):
            if not cands:
                return []
            tgt_obj = concept_map[tgt_id]
            tgt_evs = evidence_dict.get(tgt_id, [])
            llm_res = await judge_prerequisites(tgt_obj, cands, tgt_evs)
            r_scores = {
                cand["id"]: evaluate_rule_signals(tgt_obj["name"], cand["name"], tgt_evs)
                for cand in cands
            }
            return fuse_scores(tgt_id, llm_res, r_scores)

        prereq_tasks = [_score_target(tid, cands) for tid, cands in candidates_dict.items()]
        prereq_results = await asyncio.gather(*prereq_tasks)
        for edge_list in prereq_results:
            proposed_edges.extend(edge_list)

        surviving_edges, conflicts, cut_edges = await clean_graph_cycles(course_id, proposed_edges)
        cut_edge_dicts = [{"source_id": u, "target_id": v} for u, v in cut_edges]
        await save_prerequisite_edges(course_id, surviving_edges, list(candidates_dict.keys()), cut_edge_dicts)

        prereq_duration_s = time.perf_counter() - t_prereq_start
        prereq_telemetry = list(llm_telemetry)
        llm_telemetry.clear()

        total_cand_pairs = sum(len(v) for v in candidates_dict.values())
        n_concepts = len(merged_new)
        all_possible_pairs = n_concepts * (n_concepts - 1)

        prereq_stats = {
            "num_concepts": n_concepts,
            "all_possible_directed_pairs": all_possible_pairs,
            "candidate_filtered_pairs": total_cand_pairs,
            "llm_judge_calls_scheduled": sum(1 for v in candidates_dict.values() if v),
            "proposed_edges_pre_dag": len(proposed_edges),
            "surviving_edges_post_dag": len(surviving_edges),
            "cycles_cut_edges_count": len(cut_edges),
            "hard_conflicts_count": len(conflicts),
            "duration_s": round(prereq_duration_s, 3),
            "llm_api_calls_uncached": len(prereq_telemetry),
            "prompt_tokens": sum(x["prompt_tokens"] for x in prereq_telemetry),
            "completion_tokens": sum(x["completion_tokens"] for x in prereq_telemetry),
            "total_tokens": sum(x["total_tokens"] for x in prereq_telemetry),
        }

        if labeled_pairs is not None and gold_concepts is not None:
            prereq_eval_primary = evaluate_prerequisite_edges(
                labeled_pairs=labeled_pairs,
                gold_concepts=gold_concepts,
                extracted_concepts=merged_new,
                candidates_dict=candidates_dict,
                proposed_edges=proposed_edges,
                surviving_edges=surviving_edges,
                minus1_meaning=minus1_meaning,
            )
            alt_meaning = "B_to_A" if minus1_meaning == "A_to_B" else "A_to_B"
            prereq_eval_reversed = evaluate_prerequisite_edges(
                labeled_pairs=labeled_pairs,
                gold_concepts=gold_concepts,
                extracted_concepts=merged_new,
                candidates_dict=candidates_dict,
                proposed_edges=proposed_edges,
                surviving_edges=surviving_edges,
                minus1_meaning=alt_meaning,
            )

    total_duration_s = time.perf_counter() - t_start

    return {
        "mode": mode,
        "course_id": course_id,
        "doc_id": doc_id,
        "seed": seed,
        "config_snapshot": {
            "MODEL_MAIN": settings.MODEL_MAIN,
            "MODEL_FALLBACK": settings.MODEL_FALLBACK,
            "EXTRACT_PROMPT_VERSION": EXTRACT_PROMPT_VERSION,
            "PREREQ_PROMPT_VERSION": PREREQ_PROMPT_VERSION,
            "CHUNK_TOKENS": settings.CHUNK_TOKENS,
            "CHUNK_OVERLAP": settings.CHUNK_OVERLAP,
            "KEYBERT_TOP_N": settings.KEYBERT_TOP_N,
            "CHUNKS_PER_LLM_CALL": settings.CHUNKS_PER_LLM_CALL,
            "FUZZY_THRESHOLD": settings.FUZZY_THRESHOLD,
            "MERGE_COSINE_MIN": settings.MERGE_COSINE_MIN,
            "PREREQ_TOPK_COSINE": settings.PREREQ_TOPK_COSINE,
            "PREREQ_CANDIDATES": settings.PREREQ_CANDIDATES,
            "PREREQ_MAX_PER_CONCEPT": settings.PREREQ_MAX_PER_CONCEPT,
            "W_LLM": settings.W_LLM,
            "W_RULE": settings.W_RULE,
            "EDGE_MIN_SCORE": settings.EDGE_MIN_SCORE,
        },
        "extraction_stats": {
            "total_returned_before_gate": total_returned,
            "dropped_no_evidence": total_dropped_no_ev,
            "dropped_format": total_dropped_fmt,
            "rejection_rate_no_evidence": (total_dropped_no_ev / total_returned) if total_returned > 0 else 0.0,
            "valid_before_merge": len(new_concepts),
            "unique_concepts_after_merge": len(merged_new),
            "duration_s": round(extract_duration_s, 3),
            "llm_api_calls_uncached": len(extract_telemetry),
            "prompt_tokens": sum(x["prompt_tokens"] for x in extract_telemetry),
            "completion_tokens": sum(x["completion_tokens"] for x in extract_telemetry),
            "total_tokens": sum(x["total_tokens"] for x in extract_telemetry),
        },
        "concept_coverage_eval": concept_eval,
        "prerequisite_stats": prereq_stats,
        "prerequisite_eval_primary": prereq_eval_primary,
        "prerequisite_eval_reversed_direction_check": prereq_eval_reversed,
        "total_duration_s": round(total_duration_s, 3),
        "raw_outputs": {
            "concepts": [
                {
                    "id": c["id"],
                    "name": c.get("name") or c.get("canonical"),
                    "aliases": c.get("aliases", []),
                    "order": c.get("order"),
                    "evidence_chunk_id": c.get("evidence_chunk_id"),
                }
                for c in merged_new
            ],
            "dropped_concepts": dropped_concepts,
            "proposed_edges_pre_dag": proposed_edges,
            "surviving_edges_post_dag": surviving_edges,
            "cut_edges": [{"source_id": u, "target_id": v} for u, v in cut_edges],
        },
    }


async def main():
    parser = argparse.ArgumentParser(
        description="Chạy benchmark trên dataset MOOC JSON Lines (Stanford / Washington) + CoreConcepts_ML + ML_LabeledFile"
    )
    parser.add_argument("--jsonl", required=True, help="Đường dẫn tới file JSON Lines của khóa học (Stanford hoặc Washington)")
    parser.add_argument("--course-tag", default="stanford", help="Nhãn khóa học (sẽ tạo course_id = '__bench_<tag>__')")
    parser.add_argument("--core-concepts", help="Đường dẫn tới file CoreConcepts_ML (244 khái niệm, phân cách '::;')")
    parser.add_argument("--labeled-edges", help="Đường dẫn tới file ML_LabeledFile (cặp A, B, nhãn '-', '-1', '1-')")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["keybert_only", "llm_only", "full"],
        choices=["keybert_only", "llm_only", "full"],
        help="Danh sách cấu hình cần chạy",
    )
    parser.add_argument("--skip-prereq", action="store_true", help="Chỉ chạy trích xuất khái niệm (RQ1), bỏ qua bước tiên quyết")
    parser.add_argument("--keep-db", action="store_true", help="Giữ lại node của course benchmark trong Neo4j sau khi chạy xong")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định")
    parser.add_argument(
        "--minus1-dir",
        choices=["A_to_B", "B_to_A"],
        default="A_to_B",
        help="Quy ước chiều của nhãn '-1' trong ML_LabeledFile (mặc định A_to_B: A là tiên quyết của B)",
    )
    parser.add_argument("--out-dir", default="benchmark_outputs", help="Thư mục riêng lưu kết quả benchmark")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"=== 1. Đọc & làm sạch phụ đề file JSONL: {args.jsonl} ===")
    pages, video_meta_map, subtitle_tag_stats = load_mooc_jsonl(args.jsonl)
    print(f"Số video hợp lệ đã nạp: {len(pages)}")
    print(f"Tổng số thẻ phụ đề/người nói đã xóa: {sum(subtitle_tag_stats.values())}")
    print("Top 20 thẻ phụ đề bị xóa:", dict(list(subtitle_tag_stats.items())[:20]))

    gold_concepts = load_core_concepts_gold(args.core_concepts) if args.core_concepts else None
    if gold_concepts:
        print(f"Đã nạp {len(gold_concepts)} khái niệm tham chiếu từ {args.core_concepts}")

    labeled_pairs = load_labeled_edges_gold(args.labeled_edges) if args.labeled_edges else None
    if labeled_pairs:
        print(f"Đã nạp {len(labeled_pairs)} cặp nhãn tiên quyết từ {args.labeled_edges}")

    try:
        await neo4j_client.connect()
    except Exception as e:
        if args.skip_prereq:
            print(f"[CẢNH BÁO] Không kết nối được Neo4j ({e}). Đang chạy ở chế độ --skip-prereq nên hệ thống sẽ tiếp tục chạy Concept Extraction bình thường.")
        else:
            raise
    embed_model.load()

    try:
        base_course_id = f"__bench_{args.course_tag}__"
        base_doc_id = f"__bench_doc_{args.course_tag}__"

        print(f"\n=== 2. Cắt chunk & tính Embedding dùng chung ({base_doc_id}) ===")
        t0 = time.perf_counter()
        chunks, chunk_to_video_map = prepare_chunks_with_video_mapping(
            pages=pages,
            video_meta_map=video_meta_map,
            doc_id=base_doc_id,
            course_id=base_course_id,
        )
        chunk_texts = [c["text"] for c in chunks]
        embeddings = await embed_model.embed_batch(chunk_texts)
        for i, c in enumerate(chunks):
            c["embedding"] = embeddings[i]
            c["embedding_model"] = "BAAI/bge-m3"
        print(f"Đã tạo {len(chunks)} chunks từ {len(pages)} videos và tính xong embedding ({time.perf_counter() - t0:.2f}s)")

        # Lưu bảng ánh xạ chunk -> video_ID và title
        mapping_path = os.path.join(args.out_dir, f"{args.course_tag}_chunk_video_map.json")
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "jsonl_path": args.jsonl,
                    "num_videos": len(pages),
                    "num_chunks": len(chunks),
                    "removed_subtitle_tags": subtitle_tag_stats,
                    "chunk_to_video": chunk_to_video_map,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"Đã lưu bảng ánh xạ chunk -> (video_ID, title) và thống kê thẻ phụ đề tại: {mapping_path}")

        chunk_idx_to_vid = {c["index"]: c["page"] for c in chunks}

        all_mode_reports = {}
        for mode in args.modes:
            mode_course_id = f"__bench_{args.course_tag}_{mode}__"
            mode_doc_id = f"__bench_doc_{args.course_tag}_{mode}__"
            # Cập nhật doc_id/course_id trên bản sao chunks cho từng mode
            mode_chunks = []
            for c in chunks:
                c_copy = dict(c)
                c_copy["id"] = f"{mode_doc_id}:{c['index']}"
                c_copy["doc_id"] = mode_doc_id
                c_copy["course_id"] = mode_course_id
                mode_chunks.append(c_copy)

            print(f"\n=== 3. Chạy cấu hình [{mode}] (course_id={mode_course_id}) ===")
            report = await run_single_configuration(
                mode=mode,
                course_id=mode_course_id,
                doc_id=mode_doc_id,
                pages=pages,
                chunks=mode_chunks,
                embeddings=embeddings,
                gold_concepts=gold_concepts,
                labeled_pairs=labeled_pairs,
                run_prereq=(not args.skip_prereq),
                seed=args.seed,
                minus1_meaning=args.minus1_dir,
            )
            all_mode_reports[mode] = report

            mode_out_path = os.path.join(args.out_dir, f"{args.course_tag}_{mode}_result.json")
            with open(mode_out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"✔ Đã lưu kết quả JSON cấu hình [{mode}] tại: {mode_out_path}")

            # Xuất thêm file concepts.csv chuẩn để dễ kiểm tra và bốc mẫu chấm Precision
            csv_rows = []
            for c_item in report["raw_outputs"]["concepts"]:
                ev_cid = c_item.get("evidence_chunk_id") or ""
                fc_idx = int(ev_cid.split(":")[-1]) if ":" in ev_cid and ev_cid.split(":")[-1].isdigit() else 0
                vid_id = chunk_idx_to_vid.get(fc_idx, "")
                csv_rows.append({
                    "concept_id": c_item["id"],
                    "canonical_name": c_item["name"],
                    "aliases": " | ".join(c_item.get("aliases") or []),
                    "first_chunk_index": fc_idx,
                    "first_video_ID": vid_id,
                    "max_keybert_score": "1.0",
                })
            csv_fieldnames = ["concept_id", "canonical_name", "aliases", "first_chunk_index", "first_video_ID", "max_keybert_score"]
            csv_out_1 = os.path.join(args.out_dir, f"{args.course_tag}_{mode}_concepts.csv")
            csv_out_2 = os.path.join("benchmark_outputs", "baseline_matrix", args.course_tag, f"pipeline_{mode}", "concepts.csv")
            for cp in (csv_out_1, csv_out_2):
                os.makedirs(os.path.dirname(cp), exist_ok=True)
                with open(cp, "w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
                    writer.writeheader()
                    writer.writerows(csv_rows)
            print(f"✔ Đã xuất danh sách {len(csv_rows)} concepts ra CSV tại: {csv_out_1} và {csv_out_2}")

            if not args.keep_db and getattr(neo4j_client, "driver", None) is not None:
                try:
                    await cleanup_benchmark_course(mode_course_id)
                except Exception:
                    pass

        summary_path = os.path.join(args.out_dir, f"{args.course_tag}_summary.json")
        summary_data = {
            "course_tag": args.course_tag,
            "jsonl_path": args.jsonl,
            "num_videos": len(pages),
            "num_chunks": len(chunks),
            "removed_subtitle_tags_top30": dict(list(subtitle_tag_stats.items())[:30]),
            "modes_summary": {
                m: {
                    "extraction_stats": r["extraction_stats"],
                    "concept_coverage_eval": r["concept_coverage_eval"],
                    "prerequisite_stats": r["prerequisite_stats"],
                    "prerequisite_eval_primary": r["prerequisite_eval_primary"],
                    "prerequisite_eval_reversed_direction_check": r["prerequisite_eval_reversed_direction_check"],
                    "total_duration_s": r["total_duration_s"],
                }
                for m, r in all_mode_reports.items()
            },
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)
        print(f"\n=== HOÀN TẤT! Báo cáo tổng hợp lưu tại: {summary_path} ===")

    finally:
        await neo4j_client.close()


if __name__ == "__main__":
    asyncio.run(main())
