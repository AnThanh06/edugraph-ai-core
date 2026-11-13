import argparse
from collections import defaultdict
import csv
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple


CONFIGS = ["bge-m3_n12", "bge-m3_n13", "bge-m3_n14"]
COURSES = ["stanford", "washington"]


def extract_context_snippet(chunk_text: str, concept: str, window: int = 150) -> str:
    """Trích câu/đoạn ngắn quanh từ khóa để người chấm đọc lướt nhanh."""
    if not chunk_text:
        return ""
    text_clean = " ".join(chunk_text.split())
    pattern = re.compile(rf"\b{re.escape(concept)}\b", re.IGNORECASE)
    match = pattern.search(text_clean)
    if match:
        start = max(0, match.start() - window)
        end = min(len(text_clean), match.end() + window)
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(text_clean) else ""
        found_word = match.group(0)
        snippet = (
            prefix
            + text_clean[start : match.start()]
            + f" >>> {found_word} <<< "
            + text_clean[match.end() : end]
            + suffix
        )
        return snippet.strip()
    return (text_clean[: 2 * window] + "...").strip()


def load_chunks_map(chunks_csv_path: str) -> Dict[int, str]:
    """Tải chunk_index -> text."""
    chunks_map = {}
    if not os.path.exists(chunks_csv_path):
        return chunks_map
    with open(chunks_csv_path, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                idx = int(r["chunk_index"])
                chunks_map[idx] = r["text"]
            except Exception:
                continue
    return chunks_map


def mode_sample(
    sample_size: int = 100,
    seed: int = 42,
    configs: Optional[List[str]] = None,
    base_dir: str = "benchmark_outputs/baseline_matrix",
    chunks_dir: str = "benchmark_outputs/rq1_keybert_only",
    out_dir: str = "benchmark_outputs/human_eval",
) -> None:
    random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    target_configs = configs if configs else CONFIGS

    all_rows: List[Dict[str, Any]] = []
    config_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    sample_id = 1

    for config in target_configs:
        for course in COURSES:
            concepts_path = os.path.join(base_dir, course, config, "concepts.csv")
            chunks_path = os.path.join(chunks_dir, course, "chunks.csv")

            if not os.path.exists(concepts_path):
                print(f"[CẢNH BÁO] Không tìm thấy: {concepts_path}")
                continue

            chunks_map = load_chunks_map(chunks_path)

            with open(concepts_path, "r", encoding="utf-8-sig") as f:
                concepts = list(csv.DictReader(f))

            if len(concepts) <= sample_size:
                sampled = concepts
            else:
                sampled = random.sample(concepts, sample_size)

            for c in sampled:
                c_name = c["canonical_name"]
                fc_idx = int(c.get("first_chunk_index", 0))
                vid_id = c.get("first_video_ID", "")
                score = c.get("max_keybert_score", "")
                chunk_text = chunks_map.get(fc_idx, "")
                snippet = extract_context_snippet(chunk_text, c_name)

                row = {
                    "sample_id": sample_id,
                    "config": config,
                    "course": course,
                    "concept": c_name,
                    "first_video_ID": vid_id,
                    "first_chunk_index": fc_idx,
                    "max_keybert_score": score,
                    "context_snippet": snippet,
                    "is_valid_concept": "",  # Cột để bạn điền 1, 0.5 hoặc 0
                    "note": "",  # Ghi chú tùy chọn
                }
                all_rows.append(row)
                config_rows[config].append(row)
                sample_id += 1

            print(
                f"[OK] Da boc {len(sampled)} mau tu [{course.upper()}] - Cau hinh [{config}]"
            )

    fieldnames = [
        "sample_id",
        "config",
        "course",
        "concept",
        "context_snippet",
        "is_valid_concept",
        "note",
        "first_video_ID",
        "first_chunk_index",
        "max_keybert_score",
    ]
    created_files = []
    for cfg in target_configs:
        for crs in COURSES:
            crs_rows = [r for r in config_rows[cfg] if r["course"] == crs]
            if not crs_rows:
                continue
            crs_out_path = os.path.join(out_dir, f"annotation_{cfg}_{crs}.csv")
            try:
                with open(crs_out_path, "w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(crs_rows)
                created_files.append(crs_out_path)
            except PermissionError:
                print(f"[CANH BAO] File dang mo trong Excel, khong the ghi de: {crs_out_path}")

    print("\n" + "=" * 65)
    print("HOAN TAT BOC MAU!")
    print(f"Thu muc xuat: {out_dir}")
    print(f"Tao dung {len(created_files)} file rieng biet (moi file dung {sample_size} dong):")
    for fp in created_files:
        print(f"  - {fp}")
    print("=" * 65)
    print("HUONG DAN CHAM TAY:")
    print("  - Mo file CSV bang Excel.")
    print("  - Nhin cot 'concept' va cau van o cot 'context_snippet'.")
    print("  - Dien vao cot 'is_valid_concept':")
    print("      1   = Thuat ngu / Khai niem hoc thuat hop le (Strict)")
    print("      0.5 = Khai niem bien / Hoi rong hoac khuyet thanh phan phu (Borderline)")
    print("      0   = Rac / Manh cau van noi / Tu vo van (Noise)")
    print(
        "  - Luu lai file, roi chay lenh tinh diem: .\\.venv\\Scripts\\python.exe human_eval_precision.py --mode score"
    )
    print("=" * 65)


def read_xlsx_rows(path: str) -> List[Dict[str, str]]:
    import zipfile
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(path) as z:
        shared_strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            tree = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in tree.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si"):
                text = "".join(t.text for t in si.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t") if t.text)
                shared_strings.append(text)

        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        rows = sheet.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row")
        if not rows:
            return []

        # Read header row
        h_row = rows[0]
        col_map = {}
        for c in h_row.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c"):
            ref = c.attrib.get("r", "")
            t = c.attrib.get("t", "")
            val_el = c.find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v")
            val = val_el.text if val_el is not None else ""
            if t == "s" and val.isdigit() and int(val) < len(shared_strings):
                val = shared_strings[int(val)]
            col_letter = "".join([ch for ch in ref if ch.isalpha()])
            col_map[col_letter] = val.strip()

        data_rows = []
        for r in rows[1:]:
            row_dict = {}
            for c in r.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c"):
                ref = c.attrib.get("r", "")
                t = c.attrib.get("t", "")
                val_el = c.find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v")
                val = val_el.text if val_el is not None else ""
                if t == "s" and val.isdigit() and int(val) < len(shared_strings):
                    val = shared_strings[int(val)]
                col_letter = "".join([ch for ch in ref if ch.isalpha()])
                # map header if available
                header_name = col_map.get(col_letter, col_letter)
                row_dict[header_name] = val.strip()
                row_dict[col_letter] = val.strip()
            data_rows.append(row_dict)
        return data_rows


def mode_score(input_path: Optional[str] = None, filter_config: Optional[str] = None) -> None:
    target_files = []
    if input_path and os.path.isfile(input_path):
        target_files = [input_path]
    elif input_path and os.path.isdir(input_path):
        target_files = [
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.startswith("annotation_") and (f.endswith(".csv") or f.endswith(".xlsx")) and "all_600" not in f
        ]
    else:
        def_dir = "benchmark_outputs/human_eval"
        if os.path.exists(def_dir):
            course_files = [
                os.path.join(def_dir, f)
                for f in os.listdir(def_dir)
                if f.startswith("annotation_")
                and (f.endswith(".csv") or f.endswith(".xlsx"))
                and ("_stanford." in f or "_washington." in f)
                and (not filter_config or f"annotation_{filter_config}_" in f)
            ]
            if course_files:
                target_files = course_files
            else:
                target_files = [
                    os.path.join(def_dir, f)
                    for f in os.listdir(def_dir)
                    if f.startswith("annotation_")
                    and (f.endswith(".csv") or f.endswith(".xlsx"))
                    and (not filter_config or f"annotation_{filter_config}_" in f)
                ]

    if not target_files:
        print("[LOI] Khong tim thay file cham diem nao!")
        return

    stats: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    annotated_records: List[Dict[str, Any]] = []
    unfilled = 0
    scanned_count = 0
    seen_samples = set()

    for fpath in sorted(target_files):
        is_xlsx = fpath.endswith(".xlsx")
        if is_xlsx:
            raw_rows = read_xlsx_rows(fpath)
        else:
            with open(fpath, "r", encoding="utf-8-sig") as f:
                raw_rows = list(csv.DictReader(f))

        for r in raw_rows:
            cfg = r.get("config", "").strip()
            crs = r.get("course", "").strip()
            concept = r.get("concept", "").strip()
            chunk_idx = r.get("first_chunk_index", "").strip()

            # Guess cfg / crs from filename if not in row
            base_fname = os.path.basename(fpath)
            if not crs:
                for cr_cand in COURSES:
                    if cr_cand in base_fname:
                        crs = cr_cand
                        break
            if not cfg:
                m = re.match(r"annotation_(.+)_(stanford|washington)\.(csv|xlsx)", base_fname)
                if m:
                    cfg = m.group(1)

            if filter_config and cfg != filter_config:
                continue

            sid = (cfg, crs, concept, chunk_idx)
            if sid in seen_samples:
                continue
            seen_samples.add(sid)
            scanned_count += 1

            # Value can be in is_valid_concept, or column K, or trailing unnamed CSV column "" / None
            val_str = (r.get("is_valid_concept") or "").strip()
            if not val_str:
                val_str = (r.get("K") or "").strip()
            if not val_str:
                val_str = (r.get("F") or "").strip()
            if not val_str:
                val_str = (r.get("") or "").strip()
            if not val_str and None in r and r[None]:
                val_str = str(r[None][-1]).strip()

            if val_str == "":
                unfilled += 1
                continue

            try:
                score = float(val_str)
                stats[(cfg, crs)].append(score)
                annotated_records.append({
                    "config": cfg,
                    "course": crs,
                    "concept": concept,
                    "score": score,
                    "context": r.get("context_snippet", ""),
                    "video_id": r.get("first_video_ID", ""),
                    "max_keybert_score": r.get("max_keybert_score", "")
                })
            except ValueError:
                unfilled += 1

    if not stats:
        print(f"[THONG BAO] Da quet {len(target_files)} file ({scanned_count} dong).")
        print("Chua co dong nao duoc dien diem (1 hoac 0 hoac 0.5)!")
        return

    print("\n" + "=" * 95)
    print("KET QUA DO PRECISION CHAM TAY (THANG 3 MUC: 1 STRICT / 0.5 BORDERLINE / 0 NOISE)")
    print("=" * 95)
    print(
        f"{'Cau hinh':<18} | {'Khoa':<12} | {'Da cham':<8} | {'1 (Strict)':<10} | {'0.5 (Bien)':<10} | {'0 (Rac)':<8} | {'Strict P%':<10} | {'Lenient P%':<10}"
    )
    print("-" * 95)

    cfg_summary: Dict[str, List[float]] = defaultdict(list)
    export_rows = []

    for (cfg, crs), scores in sorted(stats.items()):
        total = len(scores)
        c_1 = sum(1 for s in scores if s >= 0.99)
        c_half = sum(1 for s in scores if 0.49 <= s <= 0.51)
        c_0 = sum(1 for s in scores if s <= 0.01)

        strict_p = (c_1 / total) * 100 if total > 0 else 0.0
        lenient_p = ((c_1 + c_half) / total) * 100 if total > 0 else 0.0

        cfg_summary[cfg].extend(scores)
        print(
            f"{cfg:<18} | {crs:<12} | {total:<8} | {c_1:<10} | {c_half:<10} | {c_0:<8} | {strict_p:<9.2f}% | {lenient_p:<9.2f}%"
        )
        export_rows.append({
            "config": cfg,
            "course": crs,
            "total_sampled": total,
            "count_1_strict": c_1,
            "count_0_5_borderline": c_half,
            "count_0_noise": c_0,
            "strict_precision_pct": round(strict_p, 2),
            "lenient_precision_pct": round(lenient_p, 2)
        })

    print("-" * 95)
    print("TONG HOP THEO CAU HINH (Gop ca Stanford & Washington - 200 mau moi cau hinh):")
    pooled_rows = []
    for cfg, scores in sorted(cfg_summary.items()):
        total = len(scores)
        c_1 = sum(1 for s in scores if s >= 0.99)
        c_half = sum(1 for s in scores if 0.49 <= s <= 0.51)
        c_0 = sum(1 for s in scores if s <= 0.01)

        strict_p = (c_1 / total) * 100 if total > 0 else 0.0
        lenient_p = ((c_1 + c_half) / total) * 100 if total > 0 else 0.0
        print(
            f"  - {cfg:<18} (Tong {total:>3} mau): "
            f"Strict Precision = {strict_p:>5.2f}% ({c_1}/{total}) | "
            f"Lenient Precision = {lenient_p:>5.2f}% ({c_1 + c_half}/{total})"
        )
        pooled_rows.append({
            "config": cfg,
            "course": "pooled_all",
            "total_sampled": total,
            "count_1_strict": c_1,
            "count_0_5_borderline": c_half,
            "count_0_noise": c_0,
            "strict_precision_pct": round(strict_p, 2),
            "lenient_precision_pct": round(lenient_p, 2)
        })

    if unfilled > 0:
        print(f"\nLuu y: Con {unfilled} dong chua dien diem (hoac de trong).")
    print("=" * 95)

    # Save summary JSON & CSV
    out_dir = "benchmark_outputs/human_eval"
    os.makedirs(out_dir, exist_ok=True)
    summary_json_path = os.path.join(out_dir, "human_eval_precision_summary.json")
    summary_csv_path = os.path.join(out_dir, "human_eval_precision_summary.csv")

    summary_data = {
        "per_course": export_rows,
        "pooled": pooled_rows,
        "total_evaluated_samples": len(annotated_records),
        "unfilled_count": unfilled
    }
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)

    fieldnames = [
        "config", "course", "total_sampled", "count_1_strict",
        "count_0_5_borderline", "count_0_noise",
        "strict_precision_pct", "lenient_precision_pct"
    ]
    with open(summary_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(export_rows)
        writer.writerows(pooled_rows)

    print(f"\n[OK] Da luu bao cao tong hop vao:")
    print(f"  - {summary_json_path}")
    print(f"  - {summary_csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Công cụ bốc mẫu và tính Precision chấm tay")
    parser.add_argument(
        "--mode",
        choices=["sample", "score"],
        default="sample",
        help="sample: bốc mẫu ra CSV; score: đọc CSV đã chấm để tính Precision",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Tên cấu hình cần bốc mẫu hoặc chấm riêng (ví dụ: bge-m3_n13_nostop)",
    )
    parser.add_argument("--size", type=int, default=100, help="Số mẫu mỗi khóa (mặc định 100)")
    parser.add_argument("--seed", type=int, default=42, help="Seed ngẫu nhiên (mặc định 42)")
    parser.add_argument(
        "--file",
        default=None,
        help="Đường dẫn file CSV hoặc thư mục để tính điểm (nếu để trống sẽ tự động quét các file trong benchmark_outputs/human_eval)",
    )
    args = parser.parse_args()

    if args.mode == "sample":
        target_cfgs = [args.config] if args.config else None
        mode_sample(sample_size=args.size, seed=args.seed, configs=target_cfgs)
    elif args.mode == "score":
        mode_score(input_path=args.file, filter_config=args.config)


if __name__ == "__main__":
    main()
