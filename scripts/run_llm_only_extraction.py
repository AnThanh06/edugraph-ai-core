import argparse
import asyncio
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from dotenv import load_dotenv
import httpx
import numpy as np
from rapidfuzz import fuzz

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv()

from app.config import settings
from app.concept_extraction.candidates import extract_candidates
from app.concept_extraction.llm_filter import PROMPT_TEMPLATE as PIPELINE_PROMPT_TEMPLATE
from app.concept_extraction.llm_filter import determine_language
from app.concept_extraction.mention_scanner import verify_and_map_evidence
from app.concept_extraction.merger import merge_concepts
from app.core.cache import cache, generate_cache_key
from app.core.embedding import embed_model
from app.core.text_utils import normalize_concept_key
from scripts.run_json_benchmark import (
    _singularize_en,
    evaluate_concept_coverage,
    load_core_concepts_gold,
    load_mooc_jsonl,
    prepare_chunks_with_video_mapping,
)
from scripts.run_rq1_keybert_csv import compute_strict_gold_reference


TRANSIENT_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
VALID_MODES = ("full", "llm_only")


def build_prompt_template(mode: str, keep_empty_hints_section: bool = False) -> Tuple[str, str, str]:
    """
    Xây dựng prompt template thống nhất từ prompts/concept_filter.txt cho cả 'full' và 'llm_only'.
    - Với 'full': giữ nguyên 100% chuỗi của llm_filter.PROMPT_TEMPLATE.
    - Với 'llm_only': giữ nguyên định nghĩa, luật loại trừ, naming rules, evidence rules,
      trần 25 concepts và JSON schema; chỉ gỡ câu nhắc hint list và khối === HINTS ===,
      kèm assert fail-loud nếu còn sót bất kỳ chữ hint/candidate/keyword nào.
    - Đưa sha256[:12] của template vào prompt_version để tránh kẹt cache cũ khi sửa prompt.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Mode không hợp lệ: {mode}")

    prompt_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "prompts",
        "concept_filter.txt",
    )
    with open(prompt_path, "r", encoding="utf-8") as f:
        raw_content = f.read()

    raw_lines = raw_content.split("\n")
    base_version = "v3"
    body_lines: List[str] = []
    for line in raw_lines:
        if line.startswith("PROMPT_VERSION="):
            base_version = line.split("=", 1)[1].strip()
        else:
            body_lines.append(line)

    template = "\n".join(body_lines)

    if mode == "full" or keep_empty_hints_section:
        prompt_hash = hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]
        suffix = "full" if mode == "full" else "llm_only_empty_hints"
        return template, f"{base_version}-{suffix}-{prompt_hash}", prompt_hash

    hint_instruction_pattern = re.compile(
        r"The hint list comes from an automatic keyword extractor and is noisy\.\s*"
        r"Keep only real concepts,\s*\n\s*and add real concepts it missed\.\s*"
        r"(Output at most 25 concepts\.)",
        flags=re.MULTILINE,
    )
    new_template, n_inst = hint_instruction_pattern.subn(r"\1", template)
    if n_inst != 1:
        raise AssertionError(
            f"Gỡ câu hướng dẫn HINTS thất bại (số lần khớp={n_inst}, kỳ vọng=1). "
            "Kiểm tra lại prompts/concept_filter.txt."
        )

    hints_block_pattern = re.compile(r"\n+=== HINTS ===\s*\n<<CANDIDATES>>\s*$")
    new_template, n_blk = hints_block_pattern.subn("", new_template.rstrip())
    if n_blk != 1:
        raise AssertionError(
            f"Gỡ khối === HINTS === <<CANDIDATES>> thất bại (số lần khớp={n_blk}, kỳ vọng=1)."
        )

    lowered = new_template.lower()
    for forbidden in ("<<candidates>>", "=== hints ===", "hint", "candidate", "keyword extractor"):
        if forbidden in lowered:
            raise AssertionError(
                f"Phát hiện từ khóa cấm {forbidden!r} còn sót trong prompt llm_only sau khi gỡ hints."
            )

    prompt_hash = hashlib.sha256(new_template.encode("utf-8")).hexdigest()[:12]
    return new_template, f"{base_version}-llm_only-{prompt_hash}", prompt_hash


def render_group_prompt(template: str, g_chunks: List[Dict[str, Any]], g_cands: List[List[str]]) -> Tuple[str, str, List[str]]:
    """Render prompt cho 1 nhóm chunk theo đúng chuẩn app/concept_extraction/llm_filter.py."""
    text_blocks: List[str] = []
    flat_candidates = set()
    for i, chunk in enumerate(g_chunks):
        text_blocks.append(f"[CHUNK {i + 1}]\n{chunk['text']}")
        if i < len(g_cands):
            flat_candidates.update(g_cands[i])

    merged_text = "\n\n".join(text_blocks)
    sorted_cands = sorted(flat_candidates)
    merged_candidates = ", ".join(list(flat_candidates))

    prompt = template.replace("<<TEXT>>", merged_text)
    if "<<CANDIDATES>>" in prompt:
        prompt = prompt.replace("<<CANDIDATES>>", merged_candidates)
    return prompt, merged_text, sorted_cands


def verify_prompt_equivalence(sample_chunks: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Kiểm tra tương đương chuỗi prompt từng byte giữa đường benchmark thống nhất và llm_filter.py (0 API call).
    """
    if sample_chunks is None:
        sample_chunks = [
            {"id": "c0", "index": 0, "page": 1, "text": "Linear regression minimizes squared error using gradient descent."},
            {"id": "c1", "index": 1, "page": 1, "text": "Overfitting happens when model variance is too high; regularization helps."},
        ]
    sample_cands = [["linear regression", "gradient descent"], ["overfitting", "regularization"]]

    # Đường pipeline gốc (llm_filter.py)
    pipe_text_blocks = []
    pipe_cands = set()
    for i, ch in enumerate(sample_chunks):
        pipe_text_blocks.append(f"[CHUNK {i + 1}]\n{ch['text']}")
        pipe_cands.update(sample_cands[i])
    pipe_merged_text = "\n\n".join(pipe_text_blocks)
    pipe_merged_cands = ", ".join(list(pipe_cands))
    pipe_prompt_full = PIPELINE_PROMPT_TEMPLATE.replace("<<TEXT>>", pipe_merged_text).replace("<<CANDIDATES>>", pipe_merged_cands)

    # Đường benchmark mode full
    full_tpl, full_ver, full_hash = build_prompt_template("full")
    bench_prompt_full, _, _ = render_group_prompt(full_tpl, sample_chunks, sample_cands)

    # Đường benchmark mode llm_only
    llm_tpl, llm_ver, llm_hash = build_prompt_template("llm_only")
    bench_prompt_llm_only, _, _ = render_group_prompt(llm_tpl, sample_chunks, [[] for _ in sample_chunks])

    full_exact_match = (pipe_prompt_full == bench_prompt_full)
    # Kiểm tra phần hướng dẫn + TEXT của llm_only khớp với full ngoài đoạn hints
    pipe_before_hint_line = pipe_prompt_full.split("The hint list comes from")[0]
    llm_before_cap = bench_prompt_llm_only.split("Output at most 25 concepts.")[0]
    shared_prefix_match = (pipe_before_hint_line == llm_before_cap)

    pipe_text_section = "=== TEXT ===\n" + pipe_merged_text
    text_section_match = pipe_text_section in bench_prompt_llm_only

    result = {
        "full_vs_pipeline_byte_identical": full_exact_match,
        "llm_only_shared_rules_byte_identical": shared_prefix_match,
        "llm_only_text_section_byte_identical": text_section_match,
        "full_prompt_version": full_ver,
        "llm_only_prompt_version": llm_ver,
        "full_prompt_bytes": len(bench_prompt_full.encode("utf-8")),
        "llm_only_prompt_bytes": len(bench_prompt_llm_only.encode("utf-8")),
    }
    if not (full_exact_match and shared_prefix_match and text_section_match):
        raise AssertionError(f"Kiểm tra tương đương prompt thất bại: {result}")
    return result


def parse_json_object(content: str) -> Optional[Dict[str, Any]]:
    """Parse JSON an toàn, hỗ trợ bóc thẻ <think> và markdown code fence nếu có."""
    if not content:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cleaned[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def compute_concept_name_in_text_eval(
    extracted_concepts: List[Dict[str, Any]],
    pages: List[Tuple[int, str]],
) -> Dict[str, Any]:
    """
    B10: Tách bạch với Verbatim Evidence Gate (chỉ kiểm tra câu evidence).
    Kiểm tra tỷ lệ khái niệm có tên canonical hoặc alias xuất hiện trực tiếp trong văn bản gốc.
    """
    full_norm_corpus = " " + " ".join(normalize_concept_key(text) for _, text in pages) + " "
    in_text_count = 0
    out_of_text_names: List[str] = []

    for c in extracted_concepts:
        canon = c.get("canonical") or c.get("name") or ""
        names = [canon] + list(c.get("aliases") or [])
        found = False
        for n in names:
            nk = normalize_concept_key(n)
            if not nk:
                continue
            sk = _singularize_en(nk)
            if f" {nk} " in full_norm_corpus or f" {sk} " in full_norm_corpus:
                found = True
                break
        if found:
            in_text_count += 1
        else:
            out_of_text_names.append(canon)

    total = len(extracted_concepts)
    out_count = total - in_text_count
    return {
        "total_extracted_unique_concepts": total,
        "concepts_with_name_or_alias_in_text": in_text_count,
        "concepts_name_out_of_text": out_count,
        "concepts_name_out_of_text_rate": (out_count / total) if total > 0 else 0.0,
        "sample_name_out_of_text": out_of_text_names[:30],
    }


def build_gold_comparison_rows(
    extracted_concepts: List[Dict[str, Any]],
    gold_concepts: List[Dict[str, Any]],
    pages: List[Tuple[int, str]],
) -> List[Dict[str, Any]]:
    """Xuất chi tiết từng gold concept (244 dòng) để đối chiếu trực tiếp với CoreConcepts_ML."""
    full_norm_corpus = " " + " ".join(normalize_concept_key(text) for _, text in pages) + " "

    norm_to_extracted: Dict[str, List[str]] = {}
    singular_to_extracted: Dict[str, List[str]] = {}
    for c in extracted_concepts:
        canon = c.get("canonical") or c.get("name") or ""
        for n in [canon] + list(c.get("aliases") or []):
            nk = normalize_concept_key(n)
            if not nk:
                continue
            norm_to_extracted.setdefault(nk, []).append(canon)
            singular_to_extracted.setdefault(_singularize_en(nk), []).append(canon)

    extracted_norm_keys = sorted(norm_to_extracted.keys())
    rows: List[Dict[str, Any]] = []

    for g in gold_concepts:
        variants = g["norm_variants"]
        singular_variants = {_singularize_en(v) for v in variants}
        is_present = any(f" {v} " in full_norm_corpus for v in (variants | singular_variants))

        strict_matches: List[str] = []
        for v in variants:
            strict_matches.extend(norm_to_extracted.get(v, []))
        for sv in singular_variants:
            strict_matches.extend(singular_to_extracted.get(sv, []))

        is_strict = bool(strict_matches)
        relaxed_matches = list(dict.fromkeys(strict_matches))
        if not is_strict:
            for v in variants:
                if len(v) < 3:
                    continue
                for ext_k in extracted_norm_keys:
                    if len(ext_k) >= 3 and fuzz.token_sort_ratio(v, ext_k) >= 85:
                        relaxed_matches.extend(norm_to_extracted.get(ext_k, []))
            relaxed_matches = list(dict.fromkeys(relaxed_matches))

        rows.append({
            "gold_id": g["gold_id"],
            "gold_canonical": g["canonical"],
            "gold_aliases": " | ".join(g.get("aliases") or []),
            "present_in_course_text": is_present,
            "matched_strict": is_strict,
            "matched_relaxed_secondary": is_strict or bool(relaxed_matches),
            "matched_extracted_names": " | ".join(relaxed_matches[:5]),
        })

    return rows


class OpenAICompatRunner:
    """
    Runner chung cho cả 'full' và 'llm_only' qua /chat/completions:
    - Không fallback sang model khác.
    - Ghi lại response_model thực tế API trả về để phát hiện đổi model ngầm.
    - Tách biệt logical_groups_uncached vs http_200_attempts.
    - Ghi nhận đầy đủ raw_response_record kể cả khi parse JSON hoặc gọi HTTP thất bại.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        mode: str,
        prompt_version: str,
        concurrency: int = 10,
        max_tokens: int = 8192,
        timeout: float = 120.0,
        seed: Optional[int] = 42,
        use_cache: bool = True,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("Thiếu API key. Hãy điền XAH_API_KEY trong .env hoặc truyền --api-key.")
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.mode = mode
        self.prompt_version = prompt_version
        self.semaphore = asyncio.Semaphore(concurrency)
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.seed = seed
        self.use_cache = use_cache

        self.logical_groups_uncached = 0
        self.logical_groups_cached = 0
        self.http_200_attempts = 0
        self.failed_calls = 0
        self.truncated_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.call_durations: List[float] = []
        self.observed_response_models: set[str] = set()
        self.model_mismatches: List[Dict[str, Any]] = []
        self.errors: List[Dict[str, Any]] = []
        self._stats_lock = asyncio.Lock()

    async def call_group(
        self,
        client: httpx.AsyncClient,
        group_idx: int,
        chunk_ids: List[str],
        chunk_indices: List[int],
        prompt: str,
        merged_text: str,
        sorted_cands: List[str],
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        cache_payload = {
            "mode": self.mode,
            "base_url": self.base_url,
            "text": merged_text,
            "candidates": sorted_cands,
        }
        cache_key = generate_cache_key(self.model, self.prompt_version, cache_payload)

        if self.use_cache:
            cached = cache.get(cache_key)
            if isinstance(cached, dict) and "concepts" in cached:
                async with self._stats_lock:
                    self.logical_groups_cached += 1
                raw_record = {
                    "group_idx": group_idx,
                    "chunk_ids": chunk_ids,
                    "chunk_indices": chunk_indices,
                    "cache_hit": True,
                    "attempts": 0,
                    "http_status": 200,
                    "finish_reason": "cached",
                    "response_model": cached.get("_response_model", "cached"),
                    "usage": None,
                    "parse_ok": True,
                    "error": None,
                    "raw_content": json.dumps(cached, ensure_ascii=False),
                }
                return cached, raw_record

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.seed is not None:
            payload["seed"] = self.seed

        async with self.semaphore:
            last_err = ""
            last_status: Optional[int] = None
            last_finish_reason: Optional[str] = None
            last_resp_model: Optional[str] = None
            last_usage: Optional[Dict[str, Any]] = None
            last_content = ""
            attempts = 0

            for attempt in range(1, 5):
                attempts = attempt
                t0 = time.perf_counter()
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    elapsed = time.perf_counter() - t0
                    last_status = resp.status_code

                    if resp.status_code == 400:
                        err_lower = resp.text.lower()
                        removed_param = False
                        if "response_format" in payload and ("response_format" in err_lower or "json_object" in err_lower):
                            payload.pop("response_format", None)
                            removed_param = True
                        if "seed" in payload and "seed" in err_lower:
                            payload.pop("seed", None)
                            removed_param = True
                        if removed_param:
                            continue

                    if resp.status_code in TRANSIENT_STATUS_CODES:
                        last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                        retry_after = resp.headers.get("retry-after")
                        wait_s = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(2 ** attempt, 20)
                        await asyncio.sleep(wait_s)
                        continue

                    if resp.status_code != 200:
                        last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                        last_content = resp.text
                        break

                    body = resp.json()
                    last_resp_model = body.get("model")
                    choices = body.get("choices") or []
                    last_content = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
                    last_finish_reason = choices[0].get("finish_reason") if choices else None
                    parsed = parse_json_object(last_content)

                    last_usage = body.get("usage") or {}
                    p_tok = int(last_usage.get("prompt_tokens") or 0)
                    c_tok = int(last_usage.get("completion_tokens") or 0)
                    t_tok = int(last_usage.get("total_tokens") or (p_tok + c_tok))

                    async with self._stats_lock:
                        self.http_200_attempts += 1
                        self.prompt_tokens += p_tok
                        self.completion_tokens += c_tok
                        self.total_tokens += t_tok
                        self.call_durations.append(elapsed)
                        if last_resp_model:
                            self.observed_response_models.add(str(last_resp_model))
                            if str(last_resp_model).lower() != self.model.lower():
                                self.model_mismatches.append({
                                    "group_idx": group_idx,
                                    "requested_model": self.model,
                                    "returned_model": last_resp_model,
                                })

                    if parsed is not None and isinstance(parsed.get("concepts"), list):
                        async with self._stats_lock:
                            self.logical_groups_uncached += 1
                            if last_finish_reason == "length":
                                self.truncated_calls += 1

                        if self.use_cache:
                            to_cache = dict(parsed)
                            if last_resp_model:
                                to_cache["_response_model"] = last_resp_model
                            cache.set(cache_key, to_cache)

                        raw_record = {
                            "group_idx": group_idx,
                            "chunk_ids": chunk_ids,
                            "chunk_indices": chunk_indices,
                            "cache_hit": False,
                            "attempts": attempts,
                            "http_status": last_status,
                            "finish_reason": last_finish_reason,
                            "response_model": last_resp_model,
                            "usage": last_usage,
                            "parse_ok": True,
                            "error": None,
                            "raw_content": last_content,
                        }
                        return parsed, raw_record

                    last_err = f"Invalid JSON schema (finish_reason={last_finish_reason})"
                    await asyncio.sleep(min(2 ** attempt, 10))
                except (httpx.RequestError, httpx.TimeoutException) as exc:
                    last_err = f"{exc.__class__.__name__}: {exc}"
                    await asyncio.sleep(min(2 ** attempt, 20))
                except Exception as exc:
                    last_err = f"{exc.__class__.__name__}: {exc}"
                    break

            async with self._stats_lock:
                self.failed_calls += 1
                self.errors.append({"group_idx": group_idx, "error": last_err})

            raw_record = {
                "group_idx": group_idx,
                "chunk_ids": chunk_ids,
                "chunk_indices": chunk_indices,
                "cache_hit": False,
                "attempts": attempts,
                "http_status": last_status,
                "finish_reason": last_finish_reason,
                "response_model": last_resp_model,
                "usage": last_usage,
                "parse_ok": False,
                "error": last_err,
                "raw_content": last_content,
            }
            return None, raw_record


async def run_single_mode(
    mode: str,
    course_tag: str,
    jsonl_path: str,
    pages: List[Tuple[int, str]],
    chunks: List[Dict[str, Any]],
    chunk_to_video_map: Dict[str, Dict[str, Any]],
    embeddings: Optional[List[List[float]]],
    gold_concepts: Optional[List[Dict[str, Any]]],
    api_key: str,
    base_url: str,
    model: str,
    run_out_dir: str,
    run_id: str,
    chunks_per_call: int,
    concurrency: int,
    max_tokens: int,
    timeout: float,
    seed: Optional[int],
    use_cache: bool,
    keep_empty_hints_section: bool,
    is_partial_preview: bool,
) -> Dict[str, Any]:
    """Chạy đúng một chế độ ('full' hoặc 'llm_only') qua cùng runner và lưu đủ artifact pre-gate."""
    mode_dir = os.path.join(run_out_dir, mode)
    os.makedirs(mode_dir, exist_ok=True)
    chunk_idx_to_vid = {c["index"]: c["page"] for c in chunks}

    prompt_template, prompt_version, prompt_hash = build_prompt_template(
        mode=mode,
        keep_empty_hints_section=keep_empty_hints_section,
    )
    prompt_used_path = os.path.join(mode_dir, "prompt_used.txt")
    with open(prompt_used_path, "w", encoding="utf-8") as f:
        f.write(f"# mode={mode}\n# prompt_version={prompt_version}\n# sha256_12={prompt_hash}\n\n{prompt_template}")

    if mode == "full":
        if embeddings is None:
            raise ValueError("Mode 'full' yêu cầu embeddings đã tính trước cho KeyBERT.")
        print(f"[{mode}] Đang trích xuất gợi ý KeyBERT (top_n={settings.KEYBERT_TOP_N}, MMR=0.3)...")
        kb_cands = await asyncio.to_thread(extract_candidates, chunks, embeddings)
    else:
        kb_cands = [[] for _ in chunks]

    groups = [
        (
            chunks[i : i + chunks_per_call],
            kb_cands[i : i + chunks_per_call],
        )
        for i in range(0, len(chunks), chunks_per_call)
    ]
    total_groups = len(groups)

    print(
        f"\n[{mode}] Bắt đầu gọi {model} @ {base_url} cho {len(chunks)} chunks "
        f"({total_groups} nhóm, {chunks_per_call} chunks/call, concurrency={concurrency}, max_tokens={max_tokens})..."
    )

    runner = OpenAICompatRunner(
        api_key=api_key,
        base_url=base_url,
        model=model,
        mode=mode,
        prompt_version=prompt_version,
        concurrency=concurrency,
        max_tokens=max_tokens,
        timeout=timeout,
        seed=seed,
        use_cache=use_cache,
    )

    t_extract_start = time.perf_counter()
    completed = 0
    progress_lock = asyncio.Lock()

    async with httpx.AsyncClient(timeout=timeout) as client:
        async def _process(
            g_idx: int,
            g_chunks: List[Dict[str, Any]],
            g_cands: List[List[str]],
        ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
            nonlocal completed
            prompt, merged_text, sorted_cands = render_group_prompt(prompt_template, g_chunks, g_cands)
            chunk_texts = [ch["text"] for ch in g_chunks]
            chunk_ids = [ch["id"] for ch in g_chunks]
            chunk_indices = [ch["index"] for ch in g_chunks]

            raw_dict, raw_resp_record = await runner.call_group(
                client=client,
                group_idx=g_idx,
                chunk_ids=chunk_ids,
                chunk_indices=chunk_indices,
                prompt=prompt,
                merged_text=merged_text,
                sorted_cands=sorted_cands,
            )

            valid_concepts: List[Dict[str, Any]] = []
            raw_concept_rows: List[Dict[str, Any]] = []
            stats: Dict[str, Any] = {
                "total_returned": 0,
                "dropped_no_evidence": 0,
                "dropped_format": 0,
                "dropped_list": [],
            }

            if raw_dict and isinstance(raw_dict.get("concepts"), list):
                concepts_list = raw_dict["concepts"]
                stats["total_returned"] = len(concepts_list)
                for item_idx, c in enumerate(concepts_list):
                    if not isinstance(c, dict):
                        stats["dropped_format"] += 1
                        stats["dropped_list"].append({"concept": c, "reason": "Non-dict item"})
                        raw_concept_rows.append({
                            "group_idx": g_idx,
                            "item_idx": item_idx,
                            "llm_chunk_num": None,
                            "canonical": "",
                            "aliases": [],
                            "type": None,
                            "language": None,
                            "evidence": "",
                            "gate": "format",
                            "mapped_chunk_index": None,
                            "mapped_chunk_id": None,
                        })
                        continue

                    try:
                        canonical = (c.get("canonical") or "").strip()
                        evidence = (c.get("evidence") or "").strip()
                        raw_chunk_val = c.get("chunk", 1)
                        chunk_num = int(raw_chunk_val) - 1
                        aliases = c.get("aliases") or []
                        if not isinstance(aliases, list):
                            aliases = []
                        lang = c.get("language", "vi")

                        if not canonical:
                            raw_concept_rows.append({
                                "group_idx": g_idx,
                                "item_idx": item_idx,
                                "llm_chunk_num": raw_chunk_val,
                                "canonical": "",
                                "aliases": aliases,
                                "type": c.get("type"),
                                "language": lang,
                                "evidence": evidence,
                                "gate": "empty_canonical",
                                "mapped_chunk_index": None,
                                "mapped_chunk_id": None,
                            })
                            continue

                        mapped = verify_and_map_evidence(chunk_texts, evidence, chunk_num)
                        if not mapped:
                            stats["dropped_no_evidence"] += 1
                            stats["dropped_list"].append({"concept": c, "reason": "No evidence found in chunks"})
                            raw_concept_rows.append({
                                "group_idx": g_idx,
                                "item_idx": item_idx,
                                "llm_chunk_num": raw_chunk_val,
                                "canonical": canonical,
                                "aliases": aliases,
                                "type": c.get("type"),
                                "language": lang,
                                "evidence": evidence,
                                "gate": "no_evidence",
                                "mapped_chunk_index": None,
                                "mapped_chunk_id": None,
                            })
                            continue

                        actual_idx, start, end = mapped
                        actual_chunk = g_chunks[actual_idx]
                        final_lang = determine_language(canonical, aliases, lang)

                        raw_concept_rows.append({
                            "group_idx": g_idx,
                            "item_idx": item_idx,
                            "llm_chunk_num": raw_chunk_val,
                            "canonical": canonical,
                            "aliases": aliases,
                            "type": c.get("type"),
                            "language": final_lang,
                            "evidence": evidence,
                            "gate": "pass",
                            "mapped_chunk_index": actual_chunk["index"],
                            "mapped_chunk_id": actual_chunk["id"],
                            "evidence_start": start,
                            "evidence_end": end,
                        })

                        valid_concepts.append({
                            "canonical": canonical,
                            "aliases": aliases,
                            "language": final_lang,
                            "evidence_chunk_id": actual_chunk["id"],
                            "evidence_start": start,
                            "evidence_end": end,
                            "first_chunk_index": actual_chunk["index"],
                        })
                    except Exception:
                        stats["dropped_format"] += 1
                        stats["dropped_list"].append({"concept": c, "reason": "Format error or missing keys"})
                        raw_concept_rows.append({
                            "group_idx": g_idx,
                            "item_idx": item_idx,
                            "llm_chunk_num": c.get("chunk") if isinstance(c, dict) else None,
                            "canonical": (c.get("canonical") or "") if isinstance(c, dict) else "",
                            "aliases": c.get("aliases") if isinstance(c, dict) else [],
                            "type": c.get("type") if isinstance(c, dict) else None,
                            "language": c.get("language") if isinstance(c, dict) else None,
                            "evidence": (c.get("evidence") or "") if isinstance(c, dict) else "",
                            "gate": "format",
                            "mapped_chunk_index": None,
                            "mapped_chunk_id": None,
                        })

            async with progress_lock:
                completed += 1
                if completed % 10 == 0 or completed == total_groups:
                    print(
                        f"  [{mode}] Tiến độ: {completed}/{total_groups} nhóm | "
                        f"logical_uncached={runner.logical_groups_uncached}, cached={runner.logical_groups_cached}, "
                        f"http200={runner.http_200_attempts}, failed={runner.failed_calls}, truncated={runner.truncated_calls}",
                        flush=True,
                    )
            return valid_concepts, stats, raw_resp_record, raw_concept_rows

        group_results = await asyncio.gather(*[
            _process(idx, grp_chunks, grp_cands)
            for idx, (grp_chunks, grp_cands) in enumerate(groups)
        ])

    new_concepts: List[Dict[str, Any]] = []
    raw_responses_list: List[Dict[str, Any]] = []
    raw_concepts_list: List[Dict[str, Any]] = []
    total_returned = 0
    total_dropped_no_ev = 0
    total_dropped_fmt = 0
    dropped_concepts: List[Dict[str, Any]] = []

    for concepts_grp, st, resp_rec, raw_c_rows in group_results:
        new_concepts.extend(concepts_grp)
        raw_responses_list.append(resp_rec)
        raw_concepts_list.extend(raw_c_rows)
        total_returned += st["total_returned"]
        total_dropped_no_ev += st["dropped_no_evidence"]
        total_dropped_fmt += st["dropped_format"]
        dropped_concepts.extend(st["dropped_list"])

    # A4: Ghi đầy đủ raw_llm_responses.jsonl và raw_llm_concepts.jsonl trước cổng & trước merger
    raw_resp_path = os.path.join(mode_dir, "raw_llm_responses.jsonl")
    with open(raw_resp_path, "w", encoding="utf-8") as f:
        for row in raw_responses_list:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    raw_concepts_path = os.path.join(mode_dir, "raw_llm_concepts.jsonl")
    with open(raw_concepts_path, "w", encoding="utf-8") as f:
        for row in raw_concepts_list:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[{mode}] Đang gộp khái niệm bằng 4-tier Merger ({len(new_concepts)} khái niệm qua Verbatim Gate)...")
    merged_concepts, _ = await asyncio.to_thread(merge_concepts, new_concepts, [])
    for nc in merged_concepts:
        nc["order"] = 100000 + nc.get("first_chunk_index", 0)
        nc["name"] = nc["canonical"]
    print(f"[{mode}] Gộp xong: {len(new_concepts)} -> {len(merged_concepts)} khái niệm duy nhất.")

    extract_duration_s = time.perf_counter() - t_extract_start
    total_call_time = sum(runner.call_durations)
    avg_tok_per_s = (runner.completion_tokens / total_call_time) if total_call_time > 0 else 0.0

    # A5: Kiểm tra tính hợp lệ của run
    invalid_reasons: List[str] = []
    if runner.failed_calls > 0:
        invalid_reasons.append(f"failed_calls={runner.failed_calls}")
    if runner.truncated_calls > 0:
        invalid_reasons.append(f"truncated_calls={runner.truncated_calls}")
    is_valid_run = len(invalid_reasons) == 0

    coverage_eval = (
        evaluate_concept_coverage(merged_concepts, gold_concepts, pages)
        if gold_concepts is not None
        else None
    )
    concept_name_text_eval = compute_concept_name_in_text_eval(merged_concepts, pages)
    gold_comparison_rows = (
        build_gold_comparison_rows(merged_concepts, gold_concepts, pages)
        if gold_concepts is not None
        else []
    )

    csv_rows = []
    for c in merged_concepts:
        ev_cid = c.get("evidence_chunk_id") or ""
        fc_idx = int(ev_cid.split(":")[-1]) if ":" in ev_cid and ev_cid.split(":")[-1].isdigit() else 0
        vid_id = chunk_idx_to_vid.get(fc_idx, "")
        csv_rows.append({
            "concept_id": c["id"],
            "canonical_name": c["canonical"],
            "aliases": " | ".join(c.get("aliases") or []),
            "first_chunk_index": fc_idx,
            "first_video_ID": vid_id,
            "extraction_mode": mode,
            "max_keybert_score": "",
        })

    strict_gold_ref = (
        compute_strict_gold_reference(csv_rows, gold_concepts, pages)
        if gold_concepts is not None
        else None
    )

    config_snapshot = {
        "run_id": run_id,
        "mode": mode,
        "use_keybert_hints": (mode == "full"),
        "MODEL_MAIN": model,
        "BASE_URL": base_url,
        "EXTRACT_PROMPT_VERSION": prompt_version,
        "PROMPT_SHA256_12": prompt_hash,
        "FAIR_CLEAN_NO_HINTS_PROMPT": (mode == "llm_only" and not keep_empty_hints_section),
        "TEMPERATURE": 0.0,
        "MAX_TOKENS": max_tokens,
        "RESPONSE_FORMAT": "json_object",
        "FALLBACK_ENABLED": False,
        "CHUNK_TOKENS": settings.CHUNK_TOKENS,
        "CHUNK_OVERLAP": settings.CHUNK_OVERLAP,
        "CHUNKS_PER_LLM_CALL": chunks_per_call,
        "FUZZY_THRESHOLD": settings.FUZZY_THRESHOLD,
        "MERGE_COSINE_MIN": settings.MERGE_COSINE_MIN,
        "KEYBERT_TOP_N": settings.KEYBERT_TOP_N if mode == "full" else 0,
        "CONCURRENCY": concurrency,
        "SEED": seed,
    }

    extraction_stats = {
        "is_valid_run": is_valid_run,
        "invalid_reasons": invalid_reasons,
        "total_returned_before_gate": total_returned,
        "dropped_no_evidence": total_dropped_no_ev,
        "dropped_format": total_dropped_fmt,
        "rejection_rate_no_evidence": (total_dropped_no_ev / total_returned) if total_returned > 0 else 0.0,
        "valid_before_merge": len(new_concepts),
        "unique_concepts_after_merge": len(merged_concepts),
        "duration_s": round(extract_duration_s, 3),
        "total_groups": total_groups,
        "logical_groups_uncached": runner.logical_groups_uncached,
        "logical_groups_cached": runner.logical_groups_cached,
        "http_200_attempts": runner.http_200_attempts,
        "failed_calls": runner.failed_calls,
        "truncated_calls": runner.truncated_calls,
        "prompt_tokens": runner.prompt_tokens,
        "completion_tokens": runner.completion_tokens,
        "total_tokens": runner.total_tokens,
        "avg_output_tok_per_s": round(avg_tok_per_s, 2),
        "observed_response_models": sorted(runner.observed_response_models),
        "model_mismatches_count": len(runner.model_mismatches),
    }

    report = {
        "run_id": run_id,
        "mode": mode,
        "course_tag": course_tag,
        "jsonl_path": jsonl_path,
        "num_videos": len(pages),
        "num_chunks": len(chunks),
        "is_partial_preview": is_partial_preview,
        "is_valid_run": is_valid_run,
        "invalid_reasons": invalid_reasons,
        "config_snapshot": config_snapshot,
        "extraction_stats": extraction_stats,
        "concept_coverage_eval_primary_strict_secondary_relaxed": coverage_eval,
        "strict_core_concepts_ml_reference": strict_gold_ref,
        "concept_name_in_text_eval": concept_name_text_eval,
        "model_mismatches": runner.model_mismatches,
        "errors": runner.errors,
        "artifacts": {
            "prompt_used": prompt_used_path,
            "raw_llm_responses": raw_resp_path,
            "raw_llm_concepts": raw_concepts_path,
        },
        "raw_outputs": {
            "concepts": [
                {
                    "id": c["id"],
                    "name": c["canonical"],
                    "aliases": c.get("aliases", []),
                    "order": c.get("order"),
                    "evidence_chunk_id": c.get("evidence_chunk_id"),
                }
                for c in merged_concepts
            ],
            "dropped_concepts": dropped_concepts,
        },
    }

    result_path = os.path.join(mode_dir, f"{course_tag}_{mode}_result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    summary_path = os.path.join(mode_dir, f"{course_tag}_{mode}_summary.json")
    summary_data = {
        "run_id": run_id,
        "mode": mode,
        "course_tag": course_tag,
        "jsonl_path": jsonl_path,
        "num_videos": len(pages),
        "num_chunks": len(chunks),
        "is_partial_preview": is_partial_preview,
        "is_valid_run": is_valid_run,
        "invalid_reasons": invalid_reasons,
        "config_snapshot": config_snapshot,
        "extraction_stats": extraction_stats,
        "concept_coverage_eval": coverage_eval,
        "strict_core_concepts_ml_reference": strict_gold_ref,
        "concept_name_in_text_eval": concept_name_text_eval,
        "errors_count": len(runner.errors),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    csv_fieldnames = [
        "concept_id",
        "canonical_name",
        "aliases",
        "first_chunk_index",
        "first_video_ID",
        "extraction_mode",
        "max_keybert_score",
    ]
    csv_out_1 = os.path.join(mode_dir, f"{course_tag}_{mode}_concepts.csv")
    with open(csv_out_1, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # B6: Chỉ ghi vào baseline_matrix khi chạy toàn bộ khóa (không đặt --max-videos) và run hợp lệ
    if not is_partial_preview and is_valid_run:
        matrix_csv_path = os.path.join("benchmark_outputs", "baseline_matrix", course_tag, f"pipeline_{mode}", "concepts.csv")
        os.makedirs(os.path.dirname(matrix_csv_path), exist_ok=True)
        with open(matrix_csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    if gold_comparison_rows:
        gold_csv_path = os.path.join(mode_dir, f"{course_tag}_{mode}_gold_comparison.csv")
        with open(gold_csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "gold_id",
                    "gold_canonical",
                    "gold_aliases",
                    "present_in_course_text",
                    "matched_strict",
                    "matched_relaxed_secondary",
                    "matched_extracted_names",
                ],
            )
            writer.writeheader()
            writer.writerows(gold_comparison_rows)

    return summary_data


def print_side_by_side_comparison(mode_summaries: Dict[str, Dict[str, Any]], run_out_dir: str) -> None:
    """A1 & B11: In và lưu bảng so sánh tham số + kết quả giữa các chế độ cạnh nhau."""
    modes = list(mode_summaries.keys())
    if not modes:
        return

    print("\n" + "=" * 78)
    print("BẢNG KIỂM TRA ĐỒNG NHẤT THAM SỐ & KẾT QUẢ (PRIMARY = STRICT)")
    print("=" * 78)

    if "full" in mode_summaries and "llm_only" in mode_summaries:
        c_full = mode_summaries["full"]["config_snapshot"]
        c_llm = mode_summaries["llm_only"]["config_snapshot"]
        shared_keys = [
            "MODEL_MAIN",
            "BASE_URL",
            "TEMPERATURE",
            "MAX_TOKENS",
            "RESPONSE_FORMAT",
            "FALLBACK_ENABLED",
            "CHUNK_TOKENS",
            "CHUNK_OVERLAP",
            "CHUNKS_PER_LLM_CALL",
            "FUZZY_THRESHOLD",
            "MERGE_COSINE_MIN",
            "CONCURRENCY",
            "SEED",
        ]
        all_equal = True
        print(f"{'Tham số':<24} | {'full':<24} | {'llm_only':<24} | Khớp")
        print("-" * 82)
        for k in shared_keys:
            v1, v2 = str(c_full.get(k)), str(c_llm.get(k))
            eq = (c_full.get(k) == c_llm.get(k))
            all_equal = all_equal and eq
            print(f"{k:<24} | {v1[:24]:<24} | {v2[:24]:<24} | {'OK' if eq else 'DIFF'}")
        print(f"{'use_keybert_hints':<24} | {str(c_full.get('use_keybert_hints')):<24} | {str(c_llm.get('use_keybert_hints')):<24} | (Biến độc lập)")
        print(f"==> Kiểm tra tham số kiểm soát giống nhau 100%: {'PASS' if all_equal else 'FAIL'}")

    print("\n--- Kết quả đo lường ---")
    for m, s in mode_summaries.items():
        st = s["extraction_stats"]
        cov = s.get("concept_coverage_eval") or {}
        nt = s.get("concept_name_in_text_eval") or {}
        print(
            f"[{m}] valid={s['is_valid_run']} | concepts={st['unique_concepts_after_merge']} | "
            f"Strict(in_text)={cov.get('strict_recall_in_text', 0.0):.4f} "
            f"({cov.get('strict_hits_in_text', 0)}/{cov.get('gold_concepts_present_in_text', 0)}) | "
            f"Strict(all244)={cov.get('strict_recall_all_244', 0.0):.4f} | "
            f"[Phụ] Relaxed(in_text)={cov.get('relaxed_recall_in_text', 0.0):.4f} | "
            f"logical_uncached={st['logical_groups_uncached']} | http200={st['http_200_attempts']} | "
            f"failed={st['failed_calls']} | truncated={st['truncated_calls']} | "
            f"name_out_of_text={nt.get('concepts_name_out_of_text_rate', 0.0):.4f}"
        )

    comp_path = os.path.join(run_out_dir, "comparison_summary.json")
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(mode_summaries, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu tổng hợp so sánh tại: {comp_path}")


async def run_benchmark(args: argparse.Namespace) -> int:
    random.seed(args.seed)
    np.random.seed(args.seed)

    run_id = args.run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    is_partial_preview = args.max_videos is not None and args.max_videos > 0
    suffix = f"{args.course_tag}_preview{args.max_videos}_{run_id}" if is_partial_preview else f"{args.course_tag}_{run_id}"
    run_out_dir = os.path.join(args.out_dir, suffix)
    os.makedirs(run_out_dir, exist_ok=True)

    print(f"=== RUN ID: {run_id} | OUT DIR: {run_out_dir} ===")
    print(f"=== 1. Đọc & làm sạch phụ đề: {args.jsonl} ===")
    pages, video_meta_map, subtitle_tag_stats = load_mooc_jsonl(args.jsonl)
    if is_partial_preview:
        pages = pages[: args.max_videos]
        allowed_vids = {vid for vid, _ in pages}
        video_meta_map = {k: v for k, v in video_meta_map.items() if k in allowed_vids}
    print(f"Số video hợp lệ: {len(pages)} | Thẻ phụ đề đã xóa: {sum(subtitle_tag_stats.values())}")

    gold_concepts = load_core_concepts_gold(args.core_concepts) if args.core_concepts else None
    if gold_concepts:
        print(f"Đã nạp {len(gold_concepts)} gold concepts từ {args.core_concepts}")

    base_doc_id = f"__bench_doc_{args.course_tag}__"
    base_course_id = f"__bench_{args.course_tag}__"
    print(f"\n=== 2. Nạp tokenizer (BAAI/bge-m3) & cắt chunk dùng chung (CHUNK_TOKENS={settings.CHUNK_TOKENS}, OVERLAP={settings.CHUNK_OVERLAP}) ===")
    embed_model.load()
    chunks, chunk_to_video_map = prepare_chunks_with_video_mapping(
        pages=pages,
        video_meta_map=video_meta_map,
        doc_id=base_doc_id,
        course_id=base_course_id,
    )
    print(f"Tổng số chunks: {len(chunks)}")

    chunks_csv_path = os.path.join(run_out_dir, f"{args.course_tag}_chunks.csv")
    with open(chunks_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["chunk_id", "chunk_index", "video_ID", "video_title", "char_start", "char_end", "text"],
        )
        writer.writeheader()
        for ch in chunks:
            vmeta = chunk_to_video_map[ch["id"]]
            writer.writerow({
                "chunk_id": ch["id"],
                "chunk_index": ch["index"],
                "video_ID": vmeta["video_ID"],
                "video_title": vmeta["title"],
                "char_start": ch["char_start"],
                "char_end": ch["char_end"],
                "text": ch["text"],
            })

    embeddings: Optional[List[List[float]]] = None
    if "full" in args.modes:
        print("\n=== 2b. Tính embedding chunk cho KeyBERT (mode full) ===")
        embeddings = await embed_model.embed_batch([c["text"] for c in chunks])
        for i, c in enumerate(chunks):
            c["embedding"] = embeddings[i]
            c["embedding_model"] = "BAAI/bge-m3"

    mode_summaries: Dict[str, Dict[str, Any]] = {}
    for mode in args.modes:
        mode_doc_id = f"__bench_doc_{args.course_tag}_{mode}__"
        mode_course_id = f"__bench_{args.course_tag}_{mode}__"
        mode_chunks = []
        for c in chunks:
            cc = dict(c)
            cc["id"] = f"{mode_doc_id}:{c['index']}"
            cc["doc_id"] = mode_doc_id
            cc["course_id"] = mode_course_id
            mode_chunks.append(cc)

        summary = await run_single_mode(
            mode=mode,
            course_tag=args.course_tag,
            jsonl_path=args.jsonl,
            pages=pages,
            chunks=mode_chunks,
            chunk_to_video_map=chunk_to_video_map,
            embeddings=embeddings,
            gold_concepts=gold_concepts,
            api_key=args.api_key,
            base_url=args.base_url,
            model=args.model,
            run_out_dir=run_out_dir,
            run_id=run_id,
            chunks_per_call=args.chunks_per_call,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            seed=args.seed,
            use_cache=not args.no_cache,
            keep_empty_hints_section=args.keep_empty_hints_section,
            is_partial_preview=is_partial_preview,
        )
        mode_summaries[mode] = summary

    print_side_by_side_comparison(mode_summaries, run_out_dir)

    all_valid = all(s["is_valid_run"] for s in mode_summaries.values())
    if not all_valid and not args.allow_failures:
        print("\n[ERROR] Run KHÔNG HỢP LỆ (có failed_calls > 0 hoặc truncated_calls > 0). Thoát mã lỗi 2.")
        return 2
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark RQ1 công bằng cho 'full' (KeyBERT+LLM) và 'llm_only' trên cùng một model & runner."
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["full", "llm_only"],
        choices=list(VALID_MODES),
        help="Các chế độ chạy cạnh nhau (mặc định: full llm_only)",
    )
    parser.add_argument(
        "--jsonl",
        default="data/benchmark/Captions_machine-learning_Stanford.json",
        help="Đường dẫn tới file JSONL khóa học (mặc định: Stanford)",
    )
    parser.add_argument("--course-tag", default="stanford", help="Nhãn khóa học (stanford / washington)")
    parser.add_argument(
        "--core-concepts",
        default="data/benchmark/CoreConcepts_ML",
        help="Đường dẫn tới file CoreConcepts_ML (244 gold concepts)",
    )
    parser.add_argument("--api-key", default=os.getenv("XAH_API_KEY", ""), help="API key (mặc định XAH_API_KEY trong .env)")
    parser.add_argument(
        "--base-url",
        default=os.getenv("XAH_BASE_URL", "https://api.xah.io/v1"),
        help="Base URL (mặc định XAH_BASE_URL trong .env)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("XAH_MODEL", "dungcsnd113/DeepSeek-V4.1-Flash-1017"),
        help="Tên model (mặc định XAH_MODEL trong .env)",
    )
    parser.add_argument("--out-dir", default="benchmark_outputs/rq1_deepseek_fair", help="Thư mục lưu kết quả")
    parser.add_argument("--run-id", default=None, help="Mã định danh lần chạy (mặc định tự sinh timestamp)")
    parser.add_argument("--chunks-per-call", type=int, default=settings.CHUNKS_PER_LLM_CALL)
    parser.add_argument("--concurrency", type=int, default=settings.LLM_CONCURRENCY)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cache", action="store_true", help="Không đọc/ghi cache")
    parser.add_argument(
        "--keep-empty-hints-section",
        action="store_true",
        help="Giữ nguyên wording nhắc HINTS và mục === HINTS === rỗng như concept_filter.txt gốc",
    )
    parser.add_argument("--max-videos", type=int, default=None, help="Giới hạn số video đầu tiên để chạy thử nhanh")
    parser.add_argument("--allow-failures", action="store_true", help="Không thoát mã lỗi 2 nếu có failed/truncated calls")
    parser.add_argument(
        "--verify-prompt-equivalence",
        action="store_true",
        help="Kiểm tra tương đương prompt từng byte với llm_filter.py (0 API call) rồi thoát",
    )
    args = parser.parse_args()

    if args.verify_prompt_equivalence:
        res = verify_prompt_equivalence()
        print("=== VERIFY PROMPT EQUIVALENCE (0 API CALLS) ===")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0)

    exit_code = asyncio.run(run_benchmark(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
