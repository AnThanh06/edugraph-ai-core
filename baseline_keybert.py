import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import random
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import keybert
from keybert import KeyBERT
import numpy as np
import sentence_transformers
from sentence_transformers import SentenceTransformer
import torch


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_file_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def get_git_info() -> Tuple[Optional[str], Optional[bool]]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return commit, bool(status)
    except Exception:
        return None, None


def init_keybert_model(preset: str) -> Tuple[KeyBERT, str, str, str]:
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    if preset == "bge-m3":
        model_name = "BAAI/bge-m3"
        if use_cuda:
            st_model = SentenceTransformer(
                model_name, device=device, model_kwargs={"torch_dtype": torch.float16}
            )
        else:
            st_model = SentenceTransformer(model_name, device=device)
        kw_model = KeyBERT(model=st_model)
    else:
        model_name = "all-MiniLM-L6-v2"
        kw_model = KeyBERT()
        st_model = getattr(kw_model.model, "embedding_model", None)
        if isinstance(st_model, torch.nn.Module) and use_cuda:
            st_model = st_model.to(device).half()

    actual_device = device
    actual_dtype = "float16" if use_cuda else "float32"
    emb_mod = getattr(kw_model.model, "embedding_model", None)
    if isinstance(emb_mod, torch.nn.Module):
        try:
            first_param = next(emb_mod.parameters())
            actual_device = str(first_param.device)
            actual_dtype = str(first_param.dtype).replace("torch.", "")
        except StopIteration:
            pass
    return kw_model, model_name, actual_device, actual_dtype


def write_csv_utf8_sig(
    filepath: str, fieldnames: List[str], rows: List[Dict[str, Any]]
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone pure KeyBERT baseline")
    parser.add_argument("--chunks-csv", required=True, help="Path to input chunks.csv")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument(
        "--preset",
        required=True,
        choices=["bge-m3", "keybert-default"],
        help="Model and ngram preset",
    )
    parser.add_argument("--top-n", type=int, default=5, help="Keywords per chunk")
    parser.add_argument("--ngram-min", type=int, default=1, help="Min ngram length")
    parser.add_argument("--ngram-max", type=int, default=2, help="Max ngram length")
    parser.add_argument(
        "--stop-words",
        default="english",
        choices=["english", "none"],
        help="Stop words setting: 'english' or 'none' (sets stop_words=None)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    t_start = time.perf_counter()
    set_global_seed(args.seed)

    ngram_min = 1 if args.preset == "keybert-default" else args.ngram_min
    ngram_max = 1 if args.preset == "keybert-default" else args.ngram_max
    top_n = args.top_n
    stop_words_arg: Optional[str] = None if args.stop_words == "none" else args.stop_words

    with open(args.chunks_csv, "r", encoding="utf-8-sig", newline="") as f:
        chunk_rows: List[Dict[str, str]] = list(csv.DictReader(f))

    chunk_texts: List[str] = [row["text"] for row in chunk_rows]
    kw_model, model_name, actual_device, actual_dtype = init_keybert_model(args.preset)

    t_extract_start = time.perf_counter()
    if chunk_texts:
        keywords_list = kw_model.extract_keywords(
            docs=chunk_texts,
            keyphrase_ngram_range=(ngram_min, ngram_max),
            stop_words=stop_words_arg,
            top_n=top_n,
            use_mmr=False,
            use_maxsum=False,
        )
        if len(chunk_texts) == 1 and (
            not keywords_list or not isinstance(keywords_list[0], list)
        ):
            keywords_list = [keywords_list]
    else:
        keywords_list = []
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

    os.makedirs(args.out_dir, exist_ok=True)
    write_csv_utf8_sig(
        os.path.join(args.out_dir, "raw_candidates.csv"),
        ["chunk_id", "video_ID", "candidate", "keybert_score", "rank_in_chunk"],
        raw_candidates_rows,
    )
    write_csv_utf8_sig(
        os.path.join(args.out_dir, "concepts.csv"),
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
        "preset": args.preset,
        "embedding_model": model_name,
        "versions": {
            "keybert": kb_ver,
            "sentence_transformers": sentence_transformers.__version__,
            "torch": torch.__version__,
        },
        "device": actual_device,
        "dtype": actual_dtype,
        "seed": args.seed,
        "extract_keywords_params": {
            "keyphrase_ngram_range": [ngram_min, ngram_max],
            "stop_words": stop_words_arg,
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
            "path": args.chunks_csv,
            "sha256": compute_file_sha256(args.chunks_csv),
        },
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(os.path.join(args.out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
