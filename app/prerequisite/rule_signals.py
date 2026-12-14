"""
Curriculum-Aware Structural + Lexical Rule Signals (Rules v3) for Prerequisite Scoring.

Combines three domain-agnostic pedagogical pillars computed purely from course chunks
(zero labels, zero LLM API calls):
  1. Directional Structural Prior S_dir = sigmoid(d_ord + refd + g_df) in (0, 1):
       - Robust Curriculum Order : d_ord = 0.5 * ((q25(v) - q25(u)) + (unit_peak(v) - unit_peak(u)))
       - Unit-Level RefD         : refd  = P(u | v) - P(v | u)
       - Generality Asymmetry    : g_df  = tanh(0.5 * ln((|U(u)| + 1) / (|U(v)| + 1)))
  2. Conditional Co-occurrence   : S_cooc = min(1.0, 2.0 * P(u | v)) in [0, 1]
  3. Bilingual Lexical Patterns  : S_lex  in [0, 1] across 5 academic groups L1–L5
     (English + Vietnamese with & without diacritics, alias-aware, intra-sentence buffer).

Final Rules v3 score:
    S_rule_v3(u -> v) = min(1.0, 0.55 * S_dir + 0.30 * S_cooc + 0.15 * S_lex)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Lexical Prerequisite Patterns (L1–L5: English + Vietnamese)
# ---------------------------------------------------------------------------

_CUE_L1 = (
    r"(?:requires?|needs?|depends\s+on|relies\s+on|assumes?"
    r"|yêu\s+cầu|cần\s+biết|cần\s+hiểu|cần\s+nắm|phụ\s+thuộc\s+(?:vào)?"
    r"|yeu\s+cau|can\s+biet|can\s+hieu|can\s+nam|phu\s+thuoc\s+(?:vao)?)"
)
_CUE_L2 = (
    r"(?:builds?\s+on|(?:is|are)\s+based\s+on|based\s+on|extends?|generalizes?"
    r"|dựa\s+trên|xây\s+dựng\s+từ|mở\s+rộng\s+từ|kế\s+thừa\s+từ|tổng\s+quát\s+hóa\s+từ"
    r"|dua\s+tren|xay\s+dung\s+tu|mo\s+rong\s+tu|ke\s+thua\s+tu|tong\s+quat\s+hoa\s+tu)"
)
_CUE_L3_BEFORE = (
    r"(?:before\s+(?:learning|understanding|studying|discussing)"
    r"|trước\s+khi\s+(?:học|tìm\s+hiểu|hiểu|biết|nghiên\s+cứu)"
    r"|truoc\s+khi\s+(?:hoc|tim\s+hieu|hieu|biet|nghien\s+cuu))"
)
_CUE_L3_RECALL = (
    r"(?:recall|remember|review"
    r"|nhớ\s+lại|ôn\s+lại|nhắc\s+lại|nho\s+lai|on\s+lai|nhac\s+lai)"
)
_CUE_L4 = (
    r"(?:(?:is|are)\s+used\s+(?:in|for|to)|used\s+(?:in|for|to)"
    r"|(?:is|are)\s+applied\s+(?:in|to)|applied\s+(?:in|to)"
    r"|forms?\s+the\s+basis\s+of|underlies?|leads?\s+to"
    r"|được\s+(?:dùng|sử\s+dụng|áp\s+dụng)\s+(?:trong|cho|để)|làm\s+nền\s+tảng\s+cho|dẫn\s+đến"
    r"|duoc\s+(?:dung|su\s+dung|ap\s+dung)\s+(?:trong|cho|de)|lam\s+nen\s+tang\s+cho|dan\s+den)"
)
_CUE_L5_FROM = r"(?:from|given|using|từ|cho\s+trước|sử\s+dụng|dùng|tu|cho\s+truoc|su\s+dung|dung)"
_CUE_L5_TO = (
    r"(?:to|we\s+(?:get|derive|obtain|introduce|define)"
    r"|ta\s+(?:thu\s+được|suy\s+ra|định\s+nghĩa|xây\s+dựng|giới\s+thiệu)"
    r"|ta\s+(?:thu\s+duoc|suy\s+ra|dinh\s+nghia|xay\s+dung|gioi\s+thieu))"
)

GROUP_CUE_PRECHECK: Dict[str, re.Pattern] = {
    "L1": re.compile(r"(?i)\b" + _CUE_L1 + r"\b"),
    "L2": re.compile(r"(?i)\b" + _CUE_L2 + r"\b"),
    "L3": re.compile(r"(?i)\b(?:" + _CUE_L3_BEFORE + r"|" + _CUE_L3_RECALL + r")\b"),
    "L4": re.compile(r"(?i)\b" + _CUE_L4 + r"\b"),
    "L5": re.compile(r"(?i)\b" + _CUE_L5_FROM + r"\b"),
}

# Legacy v1 patterns kept solely for historical reference/compatibility
PATTERNS = [
    r"(?i)\b(?:requires?|needs?|depends on)\b\s+{candidate}",
    r"(?i)\bbefore (?:learning|understanding)\b\s+{target}\b.*(?:need|require)\s+{candidate}",
    r"(?i)\b(?:yêu cầu|cần biết|dựa trên)\b\s+{candidate}",
    r"(?i)\btrước khi (?:học|tìm hiểu|biết)\b\s+{target}\b.*(?:cần)\s+{candidate}",
    r"(?i)\b(?:yeu cau|can biet|dua tren)\b\s+{candidate}",
    r"(?i)\btruoc khi (?:hoc|tim hieu|biet)\b\s+{target}\b.*(?:can)\s+{candidate}",
]


_EN_PLURAL_EXCEPTIONS = frozenset({
    "class", "analysis", "process", "series", "species",
    "status", "alias", "mass", "gas", "loss", "bayes", "bias", "basis",
})


def _singularize_ascii_token(tok: str) -> str:
    low = tok.lower()
    if low in _EN_PLURAL_EXCEPTIONS or len(low) <= 3:
        return tok
    if low.endswith("ies") and len(low) > 4:
        return tok[:-3] + "y"
    if low.endswith("es") and low[-3:-2] in {"s", "x", "z"}:
        return tok[:-2]
    if low.endswith("s") and not low.endswith("ss"):
        return tok[:-1]
    return tok


def _build_term_pattern_str(name: str, aliases: Optional[Sequence[str]] = None) -> str:
    """Build a case-insensitive boundary alternation matching canonical name + aliases (singular & plural)."""
    forms: List[str] = []
    seen: Set[str] = set()
    for raw in [name] + list(aliases or []):
        s = (raw or "").strip()
        if not s:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        forms.append(s)

    if not forms:
        return r"(?!x)x"

    # Match longer surface forms first so multi-word concepts match cleanly
    forms.sort(key=lambda x: (-len(x), x.lower()))
    escaped_parts: List[str] = []
    for f in forms:
        tokens = [t for t in re.split(r"[\s\-]+", f) if t]
        if not tokens:
            continue
        prefix = [re.escape(tok) for tok in tokens[:-1]]
        last_tok = tokens[-1]
        # Bidirectional singular/plural only for ASCII English words (never mangle Vietnamese diacritics)
        if re.match(r"^[A-Za-z0-9_]+$", last_tok) and len(last_tok) >= 3:
            # Normalize to singular first (e.g. "hierarchies" -> "hierarchy"), then allow both forms
            sing = last_tok
            if last_tok.lower().endswith("s") and last_tok.lower() not in _EN_PLURAL_EXCEPTIONS:
                sing = _singularize_ascii_token(last_tok)
            low_sing = sing.lower()
            if low_sing.endswith("y") and len(low_sing) > 3:
                last_pat = re.escape(sing[:-1]) + r"(?:y|ies)"
            else:
                last_pat = re.escape(sing) + r"(?:es|s)?"
        else:
            last_pat = re.escape(last_tok)
        prefix.append(last_pat)
        escaped_parts.append(r"[\s\-]+".join(prefix))

    if not escaped_parts:
        return r"(?!x)x"
    escaped_parts = list(dict.fromkeys(escaped_parts))
    return r"(?<!\w)(?:" + "|".join(escaped_parts) + r")(?!\w)"


def build_concept_regex(name: str, aliases: Optional[Sequence[str]] = None) -> re.Pattern:
    return re.compile(r"(?i)" + _build_term_pattern_str(name, aliases))


def compile_l1_to_l5_regexes(
    target_name: str,
    candidate_name: str,
    target_aliases: Optional[Sequence[str]] = None,
    candidate_aliases: Optional[Sequence[str]] = None,
) -> Dict[str, re.Pattern]:
    """Compile L1–L5 directional lexical patterns for candidate -> target."""
    T = _build_term_pattern_str(target_name, target_aliases)
    C = _build_term_pattern_str(candidate_name, candidate_aliases)

    return {
        "L1": re.compile(r"(?i)" + T + r"[^.!?\n]{0,60}\b" + _CUE_L1 + r"\b[^.!?\n]{0,60}" + C),
        "L2": re.compile(r"(?i)" + T + r"[^.!?\n]{0,60}\b" + _CUE_L2 + r"\b[^.!?\n]{0,60}" + C),
        "L3": re.compile(
            r"(?i)(?:"
            r"\b" + _CUE_L3_BEFORE + r"\b[^.!?\n]{0,40}" + T + r"[^.!?\n]{0,60}" + C
            + r"|"
            r"\b" + _CUE_L3_RECALL + r"\b[^.!?\n]{0,40}" + C + r"[^.!?\n]{0,60}" + T
            + r")"
        ),
        "L4": re.compile(r"(?i)" + C + r"[^.!?\n]{0,60}\b" + _CUE_L4 + r"\b[^.!?\n]{0,60}" + T),
        "L5": re.compile(
            r"(?i)\b" + _CUE_L5_FROM + r"\b[^.!?\n]{0,30}" + C
            + r"[^.!?\n]{0,60}\b" + _CUE_L5_TO + r"\b[^.!?\n]{0,40}" + T
        ),
    }


def evaluate_lexical_signals(
    target_name: str,
    candidate_name: str,
    chunks_text: Sequence[str],
    target_aliases: Optional[Sequence[str]] = None,
    candidate_aliases: Optional[Sequence[str]] = None,
) -> float:
    """
    Evaluate bilingual L1–L5 directional lexical cues for (candidate -> target).
    Returns S_lex in [0.0, 1.0]: 0.60 for 1 matched chunk, +0.20 per extra matched chunk (cap 1.0).
    """
    if not chunks_text or not target_name or not candidate_name:
        return 0.0

    pair_regexes: Optional[Dict[str, re.Pattern]] = None
    matched_chunks = 0

    for text in chunks_text:
        if not text:
            continue
        active_groups = [g for g, cue_pat in GROUP_CUE_PRECHECK.items() if cue_pat.search(text)]
        if not active_groups:
            continue
        if pair_regexes is None:
            pair_regexes = compile_l1_to_l5_regexes(
                target_name, candidate_name, target_aliases, candidate_aliases
            )
        if any(pair_regexes[g].search(text) for g in active_groups):
            matched_chunks += 1
            if matched_chunks >= 3:
                # 0.60 + 0.20 * (3 - 1) = 1.00 (saturated)
                return 1.0

    if matched_chunks == 0:
        return 0.0
    return min(1.0, round(0.60 + 0.20 * (matched_chunks - 1), 6))


# ---------------------------------------------------------------------------
# Course-Level Structural Index (Curriculum Order + Unit RefD + Generality)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConceptStructuralStats:
    q25: float
    unit_peak: float
    unit_set: frozenset


class CourseStructuralIndex:
    """
    Precomputed course-level mention topology enabling O(1) structural scoring
    for any (candidate -> target) pair.
    """

    def __init__(
        self,
        stats_by_concept: Dict[str, ConceptStructuralStats],
        chunk_ids_by_concept: Optional[Dict[str, Set[str]]] = None,
        chunk_text_by_id: Optional[Dict[str, str]] = None,
        num_chunks: int = 0,
        num_units: int = 0,
    ) -> None:
        self.stats_by_concept = stats_by_concept
        self.chunk_ids_by_concept = chunk_ids_by_concept or {}
        self.chunk_text_by_id = chunk_text_by_id or {}
        self.num_chunks = num_chunks
        self.num_units = num_units

    def get_shared_chunk_texts(self, candidate_id: str, target_id: str) -> List[str]:
        """Return texts of chunks mentioning both candidate and target (deterministic order)."""
        c_chunks = self.chunk_ids_by_concept.get(candidate_id)
        t_chunks = self.chunk_ids_by_concept.get(target_id)
        if not c_chunks or not t_chunks:
            return []
        shared = sorted(c_chunks & t_chunks)
        return [self.chunk_text_by_id[cid] for cid in shared if cid in self.chunk_text_by_id]

    def score_pair_components(
        self,
        candidate_id: str,
        target_id: str,
        s_lex: float = 0.0,
    ) -> Dict[str, float]:
        """
        Compute Rules v3 components and final S_rule_v3 in [0.0, 1.0] for (candidate -> target).
        """
        su = self.stats_by_concept.get(candidate_id)
        sv = self.stats_by_concept.get(target_id)
        s_lex_clamped = max(0.0, min(1.0, float(s_lex)))

        if su is None or sv is None or not su.unit_set or not sv.unit_set:
            # Neutral fallback when structural mention data is unavailable
            s_dir = 0.5
            s_cooc = 0.0
            s_rule = min(1.0, 0.55 * s_dir + 0.30 * s_cooc + 0.15 * s_lex_clamped)
            return {
                "d_ord": 0.0,
                "refd": 0.0,
                "g_df": 0.0,
                "s_dir": round(s_dir, 6),
                "s_cooc": 0.0,
                "s_lex": round(s_lex_clamped, 6),
                "s_rule_v3": round(s_rule, 6),
            }

        inter = len(su.unit_set & sv.unit_set)
        n_vu = len(su.unit_set)
        n_vv = len(sv.unit_set)

        p_u_given_v = inter / max(1, n_vv)
        p_v_given_u = inter / max(1, n_vu)
        refd = p_u_given_v - p_v_given_u

        d_ord = 0.5 * ((sv.q25 - su.q25) + (sv.unit_peak - su.unit_peak))
        g_df = math.tanh(0.5 * math.log((n_vu + 1.0) / (n_vv + 1.0)))

        s_dir = 1.0 / (1.0 + math.exp(-(d_ord + refd + g_df)))
        s_cooc = min(1.0, 2.0 * p_u_given_v)
        s_rule = min(1.0, 0.55 * s_dir + 0.30 * s_cooc + 0.15 * s_lex_clamped)

        return {
            "d_ord": round(d_ord, 6),
            "refd": round(refd, 6),
            "g_df": round(g_df, 6),
            "s_dir": round(s_dir, 6),
            "s_cooc": round(s_cooc, 6),
            "s_lex": round(s_lex_clamped, 6),
            "s_rule_v3": round(s_rule, 6),
        }


def _extract_unit_key(chunk: Dict[str, Any]) -> Tuple[Any, ...]:
    """
    Map a chunk to its natural learning unit:
      1. video_id (MOOC courses)
      2. (doc_id, heading_path) (structured textbooks / slides)
      3. (doc_id, page) (paged PDFs without headings)
      4. (doc_id, chunk_id) (fallback for flat/mock chunks)
    """
    doc_id = str(chunk.get("doc_id") or "")
    video_id = chunk.get("video_id")
    if video_id is not None and str(video_id) != "":
        return ("video", doc_id, video_id)

    heading = chunk.get("heading_path")
    if isinstance(heading, (list, tuple)):
        heading_str = " > ".join(str(x).strip() for x in heading if str(x).strip())
    else:
        heading_str = str(heading or "").strip()
    if heading_str:
        return ("heading", doc_id, heading_str)

    page = chunk.get("page")
    if page is not None and str(page) != "":
        return ("page", doc_id, page)

    return ("chunk", doc_id, str(chunk.get("chunk_id") or chunk.get("id") or chunk.get("index") or ""))


def build_course_structural_index(
    chunks: Sequence[Dict[str, Any]],
    concept_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> CourseStructuralIndex:
    """
    Build a CourseStructuralIndex from ordered course chunks.

    Each chunk dict should contain:
      - chunk_id (or id): str
      - doc_id (optional): str
      - chunk_index (or index, optional): int
      - video_id / heading_path / page (optional): unit grouping metadata
      - text (optional): str
      - mentioned_concept_ids (optional): Iterable[str] (from Neo4j MENTIONS edges)

    If concept_map ({concept_id: {"name": ..., "aliases": ...}}) is provided alongside chunk text,
    per-chunk mention multiplicity is counted via alias regex so unit_peak accurately identifies
    the unit where each concept is taught most intensively (matching MOOC benchmark parity).
    """
    if not chunks:
        return CourseStructuralIndex({})

    # Deterministic chronological sort across documents and chunks
    def _sort_key(item: Tuple[int, Dict[str, Any]]) -> Tuple[str, int, str, int]:
        pos, ch = item
        doc_s = str(ch.get("doc_id") or "")
        raw_idx = ch.get("chunk_index", ch.get("index"))
        idx_val = int(raw_idx) if raw_idx is not None and str(raw_idx).lstrip("-").isdigit() else pos
        cid_s = str(ch.get("chunk_id") or ch.get("id") or "")
        return (doc_s, idx_val, cid_s, pos)

    ordered_chunks = [ch for _, ch in sorted(enumerate(chunks), key=_sort_key)]
    n_chunks = len(ordered_chunks)

    # Assign dense chronological unit ranks 0..U-1
    unit_rank_map: Dict[Tuple[Any, ...], int] = {}
    chunk_unit_ranks: List[int] = []
    for ch in ordered_chunks:
        uk = _extract_unit_key(ch)
        if uk not in unit_rank_map:
            unit_rank_map[uk] = len(unit_rank_map)
        chunk_unit_ranks.append(unit_rank_map[uk])
    n_units = max(1, len(unit_rank_map))

    # Optional compiled regexes for exact multiplicity per chunk
    concept_regexes: Dict[str, re.Pattern] = {}
    if concept_map:
        for cid, cobj in concept_map.items():
            cname = cobj.get("name") or ""
            if cname:
                concept_regexes[cid] = build_concept_regex(cname, cobj.get("aliases"))

    c_pos_sets: Dict[str, Set[int]] = {}
    c_unit_sets: Dict[str, Set[int]] = {}
    c_unit_counts: Dict[str, Counter] = {}
    chunk_ids_by_concept: Dict[str, Set[str]] = {}
    chunk_text_by_id: Dict[str, str] = {}

    for pos, ch in enumerate(ordered_chunks):
        chunk_id = str(ch.get("chunk_id") or ch.get("id") or f"chunk_{pos}")
        text = ch.get("text") or ""
        if text:
            chunk_text_by_id[chunk_id] = text
        ur = chunk_unit_ranks[pos]

        mentioned_raw = ch.get("mentioned_concept_ids")
        if mentioned_raw is not None:
            mentioned_ids = [cid for cid in mentioned_raw if cid]
        elif concept_regexes and text:
            mentioned_ids = [cid for cid, pat in concept_regexes.items() if pat.search(text)]
        else:
            mentioned_ids = []

        for cid in mentioned_ids:
            hits = 1
            if text and cid in concept_regexes:
                found = len(concept_regexes[cid].findall(text))
                if found > 0:
                    hits = found

            c_pos_sets.setdefault(cid, set()).add(pos)
            c_unit_sets.setdefault(cid, set()).add(ur)
            c_unit_counts.setdefault(cid, Counter())[ur] += hits
            chunk_ids_by_concept.setdefault(cid, set()).add(chunk_id)

    stats_by_concept: Dict[str, ConceptStructuralStats] = {}
    denom_chunks = max(1, n_chunks - 1)
    denom_units = max(1, n_units - 1)

    for cid, pos_set in c_pos_sets.items():
        pos_arr = np.array(sorted(pos_set), dtype=float) / denom_chunks
        q25 = float(np.percentile(pos_arr, 25))
        peak_ur = c_unit_counts[cid].most_common(1)[0][0] / denom_units if c_unit_counts[cid] else 0.0
        stats_by_concept[cid] = ConceptStructuralStats(
            q25=q25,
            unit_peak=float(peak_ur),
            unit_set=frozenset(c_unit_sets[cid]),
        )

    return CourseStructuralIndex(
        stats_by_concept=stats_by_concept,
        chunk_ids_by_concept=chunk_ids_by_concept,
        chunk_text_by_id=chunk_text_by_id,
        num_chunks=n_chunks,
        num_units=n_units,
    )


# ---------------------------------------------------------------------------
# Public Scoring Entry Point (Backwards-Compatible)
# ---------------------------------------------------------------------------

def evaluate_rule_signals(
    target_name: str,
    candidate_name: str,
    target_chunks_text: Sequence[str],
    *,
    target_id: Optional[str] = None,
    candidate_id: Optional[str] = None,
    target_aliases: Optional[Sequence[str]] = None,
    candidate_aliases: Optional[Sequence[str]] = None,
    structural_index: Optional[CourseStructuralIndex] = None,
    cooc_chunks_text: Optional[Sequence[str]] = None,
) -> float:
    """
    Evaluate Rules v3 for a candidate prerequisite pair (candidate -> target).

    - When `structural_index`, `candidate_id`, and `target_id` are provided (production pipeline),
      computes the full Curriculum-Aware Structural + Lexical Rules v3 score in [0.0, 1.0].
    - When called with only `(target_name, candidate_name, target_chunks_text)` (legacy callers),
      computes bilingual L1–L5 lexical signals S_lex in [0.0, 1.0].
    """
    lex_texts: Sequence[str] = target_chunks_text
    if cooc_chunks_text is not None and len(cooc_chunks_text) > 0:
        lex_texts = cooc_chunks_text
    elif structural_index is not None and candidate_id and target_id:
        shared = structural_index.get_shared_chunk_texts(candidate_id, target_id)
        if shared:
            lex_texts = shared

    s_lex = evaluate_lexical_signals(
        target_name=target_name,
        candidate_name=candidate_name,
        chunks_text=lex_texts,
        target_aliases=target_aliases,
        candidate_aliases=candidate_aliases,
    )

    if structural_index is not None and candidate_id and target_id:
        return structural_index.score_pair_components(
            candidate_id=candidate_id,
            target_id=target_id,
            s_lex=s_lex,
        )["s_rule_v3"]

    return s_lex
