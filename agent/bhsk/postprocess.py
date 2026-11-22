"""Deterministic Stage-1 OCR post-processing & BHSK contract format normalizer.

Fixes verified ocr_pro quirks across 9996 scans (HD25), digital quotations (VP.2025.31775),
InterCare group/individual scans (6068 PL7 / PL5), 6028 corporate wordings, and SDBS endorsements
before invoking Qwen3.8.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Low-level text & number helpers
# ---------------------------------------------------------------------------

def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", _nfc(text)).strip()


def _norm_lower(text: str) -> str:
    return _norm_ws(text).lower()


def _parse_amount(token: str) -> Optional[float]:
    """Parse VN/EN currency/count string (including '(4,630,912)' accounting negatives)."""
    s = _norm_ws(token)
    if not s:
        return None
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    elif s.startswith("-"):
        neg = True
        s = s[1:].strip()

    # Keep leading numeric group only if purely numeric/currency-like
    s = re.sub(r"(?:VND|VNĐ|USD|đ|đồng)$", "", s, flags=re.IGNORECASE).strip()
    if not re.fullmatch(r"[\d.,\s]+", s):
        return None
    compact = s.replace(" ", "")
    if not re.search(r"\d", compact):
        return None

    # Grouped thousands: 1,234,567 or 1.234.567 or 40,136,317
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?", compact):
        val = float(compact.replace(",", ""))
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?", compact):
        val = float(compact.replace(".", "").replace(",", "."))
    elif re.fullmatch(r"\d{1,4}(?:[.,]\d{1,2})?", compact):
        # Plain integer or single decimal e.g. 57.3, 66.0, 299
        val = float(compact.replace(",", "."))
    else:
        digits = re.sub(r"[^\d]", "", compact)
        if not digits:
            return None
        val = float(digits)

    return -val if neg else val


def _extract_candidate_numbers(text: str) -> List[Tuple[str, float]]:
    """Extract distinct monetary/numeric tokens (>= 1,000 or %) from bilingual cell text."""
    results: List[Tuple[str, float]] = []
    # Match formatted numbers (e.g. 36,000,000 or 30.000.000) and plain >=4 digit ints
    for m in re.finditer(r"(?<!\d)(\(?\d{1,3}(?:[.,]\d{3})+\)?|\d{4,})(?!\d)", _nfc(text)):
        tok = m.group(1)
        val = _parse_amount(tok)
        if val is not None:
            results.append((tok, val))
    return results


def _detect_suspicious_tokens(text: str) -> List[Dict[str, str]]:
    """Detect malformed VND groupings ('10.500.000.00'), word+digit typos ('STBH7'), bad waits."""
    issues: List[Dict[str, str]] = []
    s = _nfc(text)

    # e.g. 10.500.000.00 (grouped thousands ending in 1-2 digits instead of 3 digits)
    for m in re.finditer(r"(?<!\d)(\d{1,3}(?:\.\d{3})+\.\d{1,2})(?!\d|%)", s):
        issues.append({"kind": "MALFORMED_MONEY_GROUP", "token": m.group(1), "detail": "Nhóm số cuối thiếu chữ số hàng nghìn"})

    # e.g. STBH7, VNĐ2 (accidental OCR trailing digit glued to insurance acronym)
    for m in re.finditer(r"\b(STBH|NĐBH|BMBH|CTBH)\d+\b", s):
        issues.append({"kind": "OCR_SUFFIX_DIGIT", "token": m.group(0), "detail": "Ký tự số thừa dính cuối thuật ngữ"})

    # Waiting period > 365 days (e.g. 635 ngày in 6068 PL5 P3)
    for m in re.finditer(r"\b(\d{3,4})\s*ngày\b", s, flags=re.IGNORECASE):
        days = int(m.group(1))
        if 365 < days < 1000 and days not in (540, 730):
            issues.append({
                "kind": "SUSPICIOUS_WAITING_DAYS",
                "token": m.group(0),
                "detail": f"Thời gian chờ {days} ngày bất thường (> 365 ngày)",
            })
    return issues


def _check_bilingual_cell(text: str, cell_meta: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Detect bilingual numeric mismatch inside a single EN/VN cell or ocr_pro value_candidates."""
    norm = _norm_ws(text)
    low = norm.lower()

    # Dual sub-limit within the same language (e.g. "21.000.000 /năm 105.000.000 /cả đời") is NOT a conflict
    has_annual = bool(re.search(r"(?:/\s*(?:năm|year)|per\s+year)", low))
    has_lifetime = bool(re.search(r"(?:/\s*(?:cả\s*đời|lifetime)|per\s+lifetime)", low))
    has_visit_or_day = bool(re.search(r"(?:/\s*(?:ngày|day|lần\s*khám|visit|đợt))", low))
    if (has_annual and has_lifetime) or (has_visit_or_day and (has_annual or has_lifetime)):
        # Only treat as dual limit when it is not an explicit EN vs VN parallel pair separated by "/"
        if not (re.search(r"[a-zA-Z]{4,}\s*/\s*[^\x00-\x7F]", low) and not has_lifetime):
            return None

    if cell_meta and isinstance(cell_meta.get("value_candidates"), list) and len(cell_meta["value_candidates"]) >= 2:
        cands = cell_meta["value_candidates"]
        nums = [v for v in cands if isinstance(v, (int, float))]
        if len(nums) >= 2 and abs(nums[0] - nums[1]) > 1:
            return {
                "kind": "MAU_THUAN_SONG_NGU",
                "en_or_first": nums[0],
                "vn_or_second": nums[1],
                "raw": norm[:180],
            }

    # Check explicit slash-separated bilingual values such as "36,000,000/ 30.000.000"
    if "/" not in norm:
        return None
    parts = [p.strip() for p in re.split(r"\s*/\s*", norm) if p.strip()]
    if len(parts) < 2:
        return None

    # Case 1: two purely/mostly numeric halves like "36,000,000" and "30.000.000"
    left_nums = _extract_candidate_numbers(parts[0])
    right_nums = _extract_candidate_numbers(parts[1])
    if len(left_nums) == 1 and len(right_nums) == 1:
        if re.fullmatch(r"[\d.,\s()-]+(?:VND|VNĐ|USD)?", parts[0], re.IGNORECASE) and re.fullmatch(
            r"[\d.,\s()-]+(?:VND|VNĐ|USD)?", parts[1], re.IGNORECASE
        ):
            v1, v2 = left_nums[0][1], right_nums[0][1]
            if abs(v1 - v2) > 1:
                return {
                    "kind": "MAU_THUAN_SONG_NGU",
                    "en_or_first": parts[0],
                    "vn_or_second": parts[1],
                    "raw": norm[:180],
                }

    # Case 2: paired lines in a multi-line bilingual cell (exact line pair EN vs VN)
    lines = [ln.strip() for ln in _nfc(text).splitlines() if ln.strip()]
    if len(lines) == 2:
        n1 = _extract_candidate_numbers(lines[0])
        n2 = _extract_candidate_numbers(lines[1])
        if len(n1) == 1 and len(n2) == 1 and abs(n1[0][1] - n2[0][1]) > 1:
            if not any(unit in lines[1].lower() for unit in ("ngày", "day", "năm", "year", "lần", "visit", "cả đời", "lifetime")):
                return {
                    "kind": "MAU_THUAN_SONG_NGU",
                    "en_or_first": lines[0],
                    "vn_or_second": lines[1],
                    "raw": norm[:180],
                }
    return None


# ---------------------------------------------------------------------------
# Contract classification
# ---------------------------------------------------------------------------

def classify_contract(raw_ocr: Dict[str, Any], source_name: str = "") -> Dict[str, Any]:
    """Classify BHSK contract rule base, document type, family code (HD-1..HD-5), and language."""
    pages = raw_ocr.get("pages") or []
    head_text = "\n".join(
        (_nfc(p.get("markdown") or p.get("text") or ""))
        for p in pages[:12]
    )
    if not head_text:
        head_text = _nfc(raw_ocr.get("markdown") or raw_ocr.get("full_text") or "")[:30000]
    all_sample = head_text + "\n" + source_name.replace("_", " ")
    low = all_sample.lower()
    lead_lines = "\n".join(_norm_lower(ln) for ln in head_text.splitlines()[:12] if ln.strip())
    lead_head = _norm_lower(head_text[:500])

    # 1. Rule base
    if "9996" in low or "doanh nghiệp ưu việt" in low or "premier health insurance for corporate" in low:
        rule_base = "9996"
    elif "6036" in low or "intercare" in low or "6068" in low:
        rule_base = "6036_INTERCARE"
    elif "benefits one" in low or "sme facility" in low or "phúc lợi nhân viên" in low:
        rule_base = "BENEFITS_ONE"
    elif "6028" in low or "khách hàng doanh nghiệp" in low or "corporate client" in low:
        rule_base = "6028"
    else:
        rule_base = "UNKNOWN"

    # 2. Document kind (check explicit header/title first so passing mentions of 'sửa đổi bổ sung' don't trigger)
    article_hits = len(re.findall(r"(?m)^(?:#+\s*|\*\*)?ĐIỀU\s+\d{1,2}\b", head_text, flags=re.IGNORECASE))
    is_sdbs_name = bool(re.search(r"(?:^|[.\s_-])(E\d{2,4}|SĐBS|SDBS|ENDORSEMENT)(?:[.\s_-]|$)", source_name, re.IGNORECASE))
    has_rule_structure = bool(re.search(r"(?:^|\n)(?:#+\s*)?PHẦN\s+I\s*[:\.\-\n]", head_text, flags=re.I))
    is_sdbs_title = bool(re.search(r"(?:^|\n)(?:#+\s*|\*\*)?(?:sửa\s+đổi\s+bổ\s+sung|endorsement\b)", lead_lines)) or (
        "sửa đổi bổ sung" in lead_head and "hợp đồng bảo hiểm" not in lead_head and "bản chào" not in lead_head
    )
    if is_sdbs_title or is_sdbs_name:
        doc_kind = "ENDORSEMENT"
    elif "bản chào" in lead_head or "tờ trình" in lead_head or "quotation" in lead_lines:
        doc_kind = "QUOTATION"
    elif article_hits >= 4 or "cá nhân/hộ gia đình" in low or "dưới 3 nhân viên" in low:
        doc_kind = "CONTRACT_INDIVIDUAL_ARTICLES"
    elif "quyết định" in low[:1500] and "quy tắc" in low[:2500] and has_rule_structure:
        doc_kind = "RULE_WORDING"
    else:
        doc_kind = "CONTRACT_GROUP"

    # 3. KLAIM contract family mapping (HD-1..HD-5)
    if doc_kind == "ENDORSEMENT":
        family_code = "SDBS"
    elif doc_kind == "RULE_WORDING":
        family_code = f"RULE_{rule_base}"
    elif rule_base == "6028":
        family_code = "HD-1"
    elif rule_base == "9996":
        family_code = "HD-2"
    elif rule_base == "6036_INTERCARE":
        family_code = "HD-4" if doc_kind == "CONTRACT_INDIVIDUAL_ARTICLES" else "HD-3"
    elif rule_base == "BENEFITS_ONE":
        family_code = "HD-5"
    else:
        family_code = "UNKNOWN"

    # 4. Language layout
    has_en = bool(re.search(r"\b(Policyholder|Insured Person|Sum Insured|Eligibility|Period of Insurance|Benefit)\b", all_sample))
    has_vi = bool(re.search(r"(Bên mua bảo hiểm|Người được bảo hiểm|Số tiền bảo hiểm|Quyền lợi|Thời hạn)", all_sample))
    if has_en and has_vi:
        language_mode = "BILINGUAL_EN_VN"
    elif has_vi:
        language_mode = "VI_ONLY"
    else:
        language_mode = "EN_ONLY"

    pol_match = re.search(
        r"(?:Policy\s*No\.?/Số\s*HĐ|Số\s*hợp\s*đồng/Policy\s*number|Số\s*HĐ|Policy\s*No\.?)[:\s]+([A-Z0-9./_-]{4,}(?:\s*\([^)]+\))?)",
        head_text,
        flags=re.IGNORECASE,
    )

    return {
        "rule_base": rule_base,
        "doc_kind": doc_kind,
        "family_code": family_code,
        "language_mode": language_mode,
        "policy_no_candidate": _norm_ws(pol_match.group(1)) if pol_match else None,
        "total_pages": len(pages) or int(raw_ocr.get("total_pages") or 1),
    }


# ---------------------------------------------------------------------------
# Geometric flattened-table reconstruction from block bboxes
# ---------------------------------------------------------------------------

def _bbox_center(bbox: List[float]) -> Tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


def _y_overlap(a: List[float], b: List[float]) -> bool:
    ya1, ya2 = a[1], a[3]
    yb1, yb2 = b[1], b[3]
    inter = max(0.0, min(ya2, yb2) - max(ya1, yb1))
    min_h = max(1.0, min(ya2 - ya1, yb2 - yb1))
    cy_diff = abs((ya1 + ya2) / 2.0 - (yb1 + yb2) / 2.0)
    return (inter / min_h) >= 0.35 or cy_diff <= 16.0


def _build_md_table(headers: List[str], rows: List[List[str]]) -> str:
    cols = max(1, len(headers))
    clean_hdr = [_norm_ws(h).replace("|", "/") for h in headers]
    lines = [
        "| " + " | ".join(clean_hdr) + " |",
        "| " + " | ".join(["---"] * cols) + " |",
    ]
    for r in rows:
        padded = list(r[:cols]) + [""] * max(0, cols - len(r))
        lines.append("| " + " | ".join(_norm_ws(c).replace("|", "/") for c in padded) + " |")
    return "\n".join(lines)


def _detect_col_anchors_from_blocks(
    blocks: List[Dict[str, Any]],
    adjacent_table: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[int, float, List[Tuple[str, float]]]]:
    """Find a horizontal row of >=3 plan headers (Select..Diamond) or inherit from adjacent table."""
    for idx, blk in enumerate(blocks):
        if not blk.get("bbox"):
            continue
        row_blocks = [b for b in blocks[idx : idx + 8] if b.get("bbox") and _y_overlap(blk["bbox"], b["bbox"])]
        if len(row_blocks) >= 3:
            sorted_row = sorted(row_blocks, key=lambda b: b["bbox"][0])
            texts = [_norm_ws(b.get("display_text") or b.get("text") or "") for b in sorted_row]
            plan_hits = sum(
                bool(re.search(r"\b(Select|Essential|Classic|Gold|Diamond|Vùng\s*[1-5]|Group\s*\d+|Nhóm\s*\d+)\b", t, re.I))
                for t in texts
            )
            if plan_hits >= 3:
                # Exclude col 0 header label if present on the left
                plan_blocks = [
                    b for b, t in zip(sorted_row, texts)
                    if not re.match(r"^(Chương trình|Phạm vi|GROUP)", t, re.I)
                ]
                if len(plan_blocks) >= 3:
                    anchors = [(_norm_ws(b.get("text") or ""), _bbox_center(b["bbox"])[0]) for b in plan_blocks]
                    left_edge = min(b["bbox"][0] for b in plan_blocks) - 35.0
                    return idx, left_edge, anchors

    if adjacent_table and isinstance(adjacent_table.get("col_edges"), list):
        edges = adjacent_table["col_edges"]
        hdrs = adjacent_table.get("header_columns") or [""] * (len(edges) - 1)
        if len(edges) >= 4:
            anchors = [(hdrs[c] if c < len(hdrs) else f"C{c}", (edges[c] + edges[c + 1]) / 2.0) for c in range(1, len(edges) - 1)]
            return 0, float(edges[1]) - 20.0, anchors
    return None


def _reconstruct_flattened_run(
    run_blocks: List[Dict[str, Any]],
    pno: int,
    adjacent_table: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Convert bbox-aligned non-table blocks into a clean Markdown grid."""
    anchor_info = _detect_col_anchors_from_blocks(run_blocks, adjacent_table=adjacent_table)
    if not anchor_info:
        return None
    start_idx, label_max_x, anchors = anchor_info
    if len(anchors) < 3:
        return None

    pre_notes = [
        _norm_ws(b.get("display_text") or b.get("text") or "")
        for b in run_blocks[:start_idx]
        if _norm_ws(b.get("display_text") or b.get("text") or "")
    ]
    body_blocks = [b for b in run_blocks[start_idx:] if b.get("bbox")]
    if len(body_blocks) < 4:
        return None

    # Group into y-bands sequentially (preserves vertical flow even on slight skew)
    rows_raw: List[List[Dict[str, Any]]] = []
    for b in sorted(body_blocks, key=lambda x: ((x["bbox"][1] + x["bbox"][3]) / 2.0, x["bbox"][0])):
        if not rows_raw:
            rows_raw.append([b])
            continue
        prev = rows_raw[-1]
        if any(_y_overlap(pb["bbox"], b["bbox"]) for pb in prev):
            prev.append(b)
        else:
            rows_raw.append([b])

    num_val_cols = len(anchors)
    grid_rows: List[List[str]] = []
    leading_rows_with_values = 0
    for rb in rows_raw:
        # Check if single wide heading/paragraph that starts a brand new section (skip full-width notes? keep as label row)
        row_cells = [""] * (num_val_cols + 1)
        val_hits = 0
        for b in sorted(rb, key=lambda x: x["bbox"][0]):
            txt = _norm_ws(b.get("display_text") or b.get("text") or "")
            if not txt:
                continue
            cx, _ = _bbox_center(b["bbox"])
            width = b["bbox"][2] - b["bbox"][0]
            if cx < label_max_x and width < 650:
                row_cells[0] = (row_cells[0] + " " + txt).strip() if row_cells[0] else txt
            elif cx < label_max_x and b["bbox"][2] > anchors[-1][1] * 0.8:
                # Full-width section header
                row_cells[0] = txt
            else:
                # Map to nearest value column anchor
                best_col = min(range(num_val_cols), key=lambda ci: abs(cx - anchors[ci][1]))
                row_cells[best_col + 1] = (row_cells[best_col + 1] + " " + txt).strip() if row_cells[best_col + 1] else txt
                val_hits += 1

        if val_hits >= 2:
            leading_rows_with_values += 1
        elif grid_rows and row_cells[0] and val_hits == 0 and row_cells[0].startswith(("-", "•", "| -")):
            # Continuation bullet belonging to col 0 of previous or next row
            grid_rows[-1][0] = (grid_rows[-1][0] + " " + row_cells[0]).strip()
            continue

        grid_rows.append(row_cells)

    if leading_rows_with_values < 1 or not grid_rows:
        return None

    headers = ["Quyền lợi / Hạng mục"] + [re.sub(r"\s*Vùng.*$", "", a[0]).strip() or f"Col{i+1}" for i, a in enumerate(anchors)]
    return {
        "page": pno,
        "pre_notes": pre_notes,
        "headers": headers,
        "rows": grid_rows,
        "markdown": _build_md_table(headers, grid_rows),
    }


# ---------------------------------------------------------------------------
# Logical table repair, splitting, colspan dedup, and math verification
# ---------------------------------------------------------------------------

SECTION_SPLIT_PATTERNS: List[Tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"(?:PART\s*I[X]|PH[AẦ]N\s*I[X]|SUMMAT?[RY]\s+TABLE|B[AẢẰ]NG\s+T[ỔỒ]NG\s+H[ỢƠ]P)", re.I), "summary_table", "PART IX - SUMMARY TABLE"),
    (re.compile(r"(?:PART\s*V(?:III|\s*I{3})|PH[AẦ]N\s*V(?:III|\s*I{3})|LIST\s+OF\s+INSURED\s+PERSONS|DANH\s+SÁCH\s+(?:THAM\s+GIA|NGƯỜI\s+ĐƯỢC\s+BẢO\s+HIỂM))", re.I), "insured_roster", "PART VIII - LIST OF INSURED PERSONS"),
    (re.compile(r"(?:PART\s*V(?:II|\s*I{2})|PH[AẦ]N\s*V(?:II|\s*I{2})|EXCLUDED|LOẠI\s+TRỪ\s+THANH\s+TOÁN)", re.I), "excluded_providers", "PART VII - EXCLUDED MEDICAL FACILITIES"),
    (re.compile(r"(?:PART\s*V[IÌỈĨÍỊ]|PH[AẦ]N\s*V[IÌỈĨÍỊ]|PH[AẨ]N\s*V[IÌĨ]|PREMIUM\s+WORKSHEET|BẢNG\s+TÍNH\s+PHÍ|Currency\s*/\s*Đơn\s+vị\s+tiền\s+tệ\s*:\s*VND)", re.I), "premium_worksheet", "PART VI - PREMIUM WORKSHEET"),
    (re.compile(r"(?:PART\s*V\b|PH[AẦẢ]N\s*V\b|BENEFIT\s+TABLE|TABLE\s+OF\s+BENEFITS|BẢNG\s+QUYỀN\s+LỢI)", re.I), "benefit_table", "PART V - BENEFIT TABLE"),
    (re.compile(r"^\s*\d+\.\s*BẢO\s+HIỂM\s+(?:THAI\s+SẢN|NHA\s+KHOA|TAI\s+NẠN)", re.I), "benefit_table", ""),
]


def _classify_table_role(headers: List[str], rows: List[List[str]], section_path: List[str], hint_title: str = "") -> str:
    joined_hdr = " ".join(_norm_ws(h) for h in headers).lower()
    joined_path = " ".join(_norm_ws(s) for s in section_path).lower()
    top_rows = " ".join(_norm_ws(c) for r in rows[:3] for c in r[:3]).lower()
    sample = " ".join([hint_title.lower(), joined_path, joined_hdr, top_rows])

    if re.search(r"(summat?[ry]\s+table|part\s*ix|phần\s*ix|bảng\s*tổng\s*hợp|bằng\s*tổng\s*hợp)", sample):
        return "summary_table"
    if re.search(r"(adjusted\s+premium|add/del|endor\s*no|sđbs|tăng\s*\+\s*giảm)", sample):
        return "endorsement_roster"
    if re.search(r"(ssoid|name\s+of\s+employ|card'?s\s+no|mã\s+nhân\s+viên|danh\s+sách\s+người\s+được\s+bảo\s+hiểm|part\s*viii)", sample):
        return "insured_roster"
    if re.search(r"(premium\s+worksheet|bảng\s+tính\s+phí|part\s*vi\b|phần\s*vi\b)", sample):
        return "premium_worksheet"
    if re.search(r"(excluded|black\s*list|csyt\s*bị\s*loại\s*trừ|part\s*vii|phần\s*vii)", sample):
        return "excluded_providers"
    if len(headers) <= 3 and ("thời hạn bảo hiểm" in sample or "điều kiện tham gia" in sample or "the policy holder" in sample):
        return "kv_schedule"
    if any(k in sample for k in ("quyen loi", "quyền lợi", "benefit", "select", "mng1", "manager", "nha khoa", "thai sản", "nội trú")):
        return "benefit_table"
    return "general_table"


def _row_is_edge_noise(col_vals: List[str]) -> bool:
    """True if a table column contains short repeated stamp/OCR noise (e.g. '.Ở * S.6')."""
    non_empty = [_norm_ws(v) for v in col_vals if _norm_ws(v)]
    if len(non_empty) < 2:
        return False
    if max(len(v) for v in non_empty) > 15:
        return False
    # If mostly pure numbers or currency, keep it!
    if any(re.search(r"\d{3,}", v) for v in non_empty):
        return False
    most_common, cnt = Counter(non_empty).most_common(1)[0]
    if cnt / len(col_vals) < 0.6:
        return False
    non_word = len(re.findall(r"[^\w\sÀ-ỹ]", most_common))
    return non_word >= 2 or len(most_common) <= 4


def _collect_logical_tables(raw_ocr: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Assemble page tables by table_id, strip noise columns, split merged section headers."""
    grouped: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    cleanup_notes: List[Dict[str, Any]] = []

    for page in raw_ocr.get("pages") or []:
        pno = int(page.get("page_number") or 0)
        doc = page.get("document")
        blocks = (doc or {}).get("blocks", []) if doc else []

        # Fallback to legacy page["tables"] if page["document"] is absent
        if not blocks and page.get("tables"):
            for tbl in page["tables"]:
                tid = str(tbl.get("table_id") or f"tbl_p{pno}")
                is_cont = bool(tbl.get("continuation"))
                skip = int(tbl.get("repeated_header_rows") or 0) if is_cont else 0
                raw_rows = tbl.get("rows") or []
                if tid not in grouped:
                    grouped[tid] = {
                        "table_id": tid,
                        "pages": [],
                        "header_columns": tbl.get("header_columns") or (raw_rows[0] if raw_rows else []),
                        "section_path": [],
                        "currency": tbl.get("currency"),
                        "col_edges": tbl.get("col_edges"),
                        "row_records": [],
                    }
                    order.append(tid)
                entry = grouped[tid]
                if pno not in entry["pages"]:
                    entry["pages"].append(pno)
                for r_idx, r in enumerate(raw_rows[skip:], start=skip):
                    texts = [_nfc(c.get("text", c) if isinstance(c, dict) else str(c)) for c in r]
                    entry["row_records"].append({
                        "page": pno, "orig_row": r_idx, "is_cont": is_cont,
                        "texts": texts, "cells": [c if isinstance(c, dict) else {"text": texts[i]} for i, c in enumerate(r)],
                    })
            continue

        for blk in blocks:
            if blk.get("type") != "table":
                continue
            tbl = blk["table"]
            tid = str(tbl.get("table_id") or f"tbl_p{pno}")
            is_cont = bool(tbl.get("continuation"))
            skip = int(tbl.get("repeated_header_rows") or 0) if is_cont else 0
            cells_grid = tbl.get("cells") or []
            rows_grid = tbl.get("rows") or []

            if tid not in grouped:
                hdrs = [ref.get("label", "") for ref in (tbl.get("header_ref") or [])] or tbl.get("header_columns") or (rows_grid[0] if rows_grid else [])
                grouped[tid] = {
                    "table_id": tid,
                    "pages": [],
                    "header_columns": [_nfc(h) for h in hdrs],
                    "section_path": list(blk.get("section_path") or []),
                    "currency": tbl.get("currency"),
                    "col_edges": tbl.get("col_edges"),
                    "row_records": [],
                }
                order.append(tid)
            entry = grouped[tid]
            if pno not in entry["pages"]:
                entry["pages"].append(pno)

            num_rows = max(len(cells_grid), len(rows_grid))
            for r_idx in range(skip, num_rows):
                c_row = cells_grid[r_idx] if r_idx < len(cells_grid) else []
                t_row = rows_grid[r_idx] if r_idx < len(rows_grid) else [c.get("text", "") for c in c_row]
                # Skip propagated header repeats flagged per-cell
                if is_cont and c_row and all(c.get("repeated_header") for c in c_row):
                    continue
                entry["row_records"].append({
                    "page": pno,
                    "orig_row": r_idx,
                    "is_cont": is_cont,
                    "texts": [_nfc(x) for x in t_row],
                    "cells": c_row if c_row else [{"text": _nfc(x)} for x in t_row],
                })

    # Post-process each logical table: strip trailing noise cols + split glued sections
    final_tables: List[Dict[str, Any]] = []
    for tid in order:
        raw_tbl = grouped[tid]
        records = raw_tbl["row_records"]
        if not records:
            continue

        # Strip edge stamp noise column if detected (e.g. col 10 '.Ở * S.6' on 6068 PL5 P1)
        max_cols = max(len(rec["texts"]) for rec in records)
        if max_cols >= 4:
            last_col_vals = [rec["texts"][-1] if len(rec["texts"]) == max_cols else "" for rec in records]
            if _row_is_edge_noise(last_col_vals):
                for rec in records:
                    if len(rec["texts"]) == max_cols:
                        rec["texts"] = rec["texts"][:-1]
                        rec["cells"] = rec["cells"][:-1]
                if len(raw_tbl["header_columns"]) == max_cols:
                    raw_tbl["header_columns"] = raw_tbl["header_columns"][:-1]
                cleanup_notes.append({
                    "kind": "NOISE_COLUMN_REMOVED",
                    "table_id": tid,
                    "pages": raw_tbl["pages"],
                    "detail": f"Đã loại cột nhiễu biên phải ({last_col_vals[0]!r})",
                })

        # Split merged tables whenever a major boundary marker appears inside row_records
        segments: List[Dict[str, Any]] = []
        cur_seg: Dict[str, Any] = {
            "table_id": tid,
            "hint_title": "",
            "row_records": [],
            "header_columns": list(raw_tbl["header_columns"]),
            "section_path": list(raw_tbl["section_path"]),
            "currency": raw_tbl["currency"],
        }

        for idx, rec in enumerate(records):
            row_txt_joined = " | ".join(_norm_ws(x) for x in rec["texts"] if _norm_ws(x))
            c0_norm = _norm_ws(rec["texts"][0]) if rec["texts"] else ""
            matched_split: Optional[Tuple[str, str]] = None
            # Only trigger split on row banner / cell 0 header (not arbitrary body prose!)
            first_cells_unique = len({_norm_lower(x) for x in rec["texts"] if _norm_ws(x)})
            looks_like_banner = (first_cells_unique == 1) or len(c0_norm) <= 130
            if looks_like_banner and (idx > 0 or rec["is_cont"] or any(p.match(c0_norm) for p, _, _ in SECTION_SPLIT_PATTERNS[:5])):
                for pat, role_name, std_title in SECTION_SPLIT_PATTERNS:
                    if pat.search(c0_norm):
                        # Avoid splitting on incidental mentions inside long multi-sentence paragraphs
                        if len(c0_norm) <= 160:
                            matched_split = (role_name, std_title or c0_norm)
                            break

            if matched_split and cur_seg["row_records"]:
                cur_role = cur_seg.get("forced_role") or _classify_table_role(
                    cur_seg["header_columns"],
                    [r["texts"] for r in cur_seg["row_records"]],
                    cur_seg["section_path"],
                    cur_seg.get("hint_title", ""),
                )
                # Do not split off just the top 1-2 header rows when role stays benefit_table (e.g. VP P2 row 1)
                same_role_top_header = (matched_split[0] == cur_role and idx <= 2 and not rec["is_cont"])
                if not same_role_top_header:
                    segments.append(cur_seg)
                    cur_seg = {
                        "table_id": f"{tid}_split{len(segments)+1}",
                        "hint_title": matched_split[1],
                        "forced_role": matched_split[0],
                        "row_records": [],
                        "header_columns": [],
                        "section_path": [matched_split[1]],
                        "currency": raw_tbl["currency"],
                    }
                    cleanup_notes.append({
                        "kind": "MERGED_TABLE_SPLIT",
                        "table_id": tid,
                        "page": rec["page"],
                        "detail": f"Tách bảng bị dính tại '{matched_split[1]}' (Trang {rec['page']})",
                    })
            elif matched_split and not cur_seg["hint_title"]:
                cur_seg["hint_title"] = matched_split[1]
                cur_seg["forced_role"] = matched_split[0]

            cur_seg["row_records"].append(rec)

        if cur_seg["row_records"]:
            segments.append(cur_seg)

        for seg in segments:
            s_rows = [r["texts"] for r in seg["row_records"]]
            pages_used = sorted({r["page"] for r in seg["row_records"]})
            role = seg.get("forced_role") or _classify_table_role(
                seg["header_columns"], s_rows, seg["section_path"], seg.get("hint_title", "")
            )
            hdrs = seg["header_columns"] or s_rows[0]
            final_tables.append({
                "table_id": seg["table_id"],
                "source_table_id": tid,
                "role": role,
                "hint_title": seg.get("hint_title") or "",
                "pages": pages_used,
                "section_path": seg["section_path"],
                "currency": seg["currency"],
                "header_columns": hdrs,
                "row_records": seg["row_records"],
            })

    return final_tables, cleanup_notes


def _format_and_audit_table(tbl: Dict[str, Any], warnings: List[Dict[str, Any]]) -> str:
    """Render deduplicated table markdown (fixing colspan 6x repeat & merged headers) and run cell QA."""
    records = tbl["row_records"]
    role = tbl["role"]
    pages = tbl["pages"]
    page_tag = f"tr. {pages[0]}" if len(pages) == 1 else f"tr. {pages[0]}–{pages[-1]}"

    # Compact statistical digest for huge insured rosters (PART VIII) instead of 300KB raw rows
    if role == "insured_roster" and len(records) > 35:
        stats = _summarize_insured_roster(tbl)
        tbl["roster_stats"] = stats
        return (
            f"#### Bảng Danh sách NĐBH (`{tbl['table_id']}`, {page_tag})\n"
            f"- Tổng số dòng NĐBH phân tích được: **{stats['total_rows']}** (STT từ `{stats['stt_min']}` đến `{stats['stt_max']}`)\n"
            f"- Phân bổ theo Nhóm: `{stats['groups']}`\n"
            f"- Phân bổ theo Đơn vị (top): `{stats['top_units']}`\n"
            f"- Tổng phí cộng theo cột: `{stats['premium_sum']:,.0f}` VNĐ ({stats['premium_rows_parsed']} dòng có số phí)\n"
            f"- Ghi chú: Đã tổng hợp bằng Python để tránh làm tràn context Qwen3.8.\n"
        )

    out_lines: List[str] = []
    title = tbl["hint_title"] or f"Bảng {tbl['table_id']} ({role})"
    out_lines.append(f"#### {title} [{page_tag}]")

    col_count = max(len(r["texts"]) for r in records)
    md_rows: List[List[str]] = []
    dedup_collapsed = 0

    for rec_idx, rec in enumerate(records):
        texts = list(rec["texts"])
        cells = list(rec["cells"])
        pno = rec["page"]

        # Fix tail-merged column header like ['Gold\nDiamond', 'Gold\nDiamond'] -> ['Gold', 'Diamond']
        if len(texts) >= 6 and any("Gold" in _norm_ws(x) and "Diamond" in _norm_ws(x) for x in texts[-2:]):
            if _norm_ws(texts[-2]) == _norm_ws(texts[-1]) == "Gold Diamond":
                texts[-2], texts[-1] = "Gold", "Diamond"
                warnings.append({
                    "type": "HEADER_SPLIT_REPAIRED",
                    "page": pno,
                    "table_id": tbl["table_id"],
                    "detail": "Tách hai cột gộp 'Gold Diamond' thành 'Gold' | 'Diamond'",
                })
        if len(texts) >= 6 and _norm_ws(texts[-2]) == _norm_ws(texts[-1]) == "Vùng 4 Vùng 5":
            texts[-2], texts[-1] = "Vùng 4", "Vùng 5"

        # Collapse full-row colspan banner ONLY when ALL columns >=0 repeat identical banner text
        non_empty = [_norm_ws(x) for x in texts if _norm_ws(x)]
        if len(texts) >= 2 and len(non_empty) == len(texts) and len(set(non_empty)) == 1 and (len(texts) >= 3 or len(non_empty[0]) >= 35):
            banner_txt = non_empty[0]
            if md_rows:
                out_lines.append(_build_rows_md(md_rows, col_count))
                md_rows = []
            out_lines.append(f"\n**[Mục / Ghi chú toàn hàng | tr. {pno}]**: {banner_txt}\n")
            dedup_collapsed += 1
            continue

        # Check each cell in the row for bilingual conflict, suspicious numbers, or sparse merge
        row_label = _norm_ws(texts[0]) if texts else ""
        row_is_sparse_data = False
        if role == "benefit_table" and rec["is_cont"] and row_label and len(texts) >= 4:
            if all(not _norm_ws(x) for x in texts[1:]) and not re.search(
                r"(PART|PHẦN|TABLE OF BENEFITS|QUYỀN LỢI BẢO HIỂM|SUM\s+INSURED|PREMIUM\s+RATE|GROUP\s+PERSONAL\s+LIFE|MEDICAL\s+EXPENSES|Currency|^[A-Z]\.\s)",
                row_label,
                re.I,
            ):
                row_is_sparse_data = True

        for ci, txt in enumerate(texts):
            c_meta = cells[ci] if ci < len(cells) else None
            if ci > 0:
                biling = _check_bilingual_cell(txt, c_meta)
                if biling:
                    hdr_name = _norm_ws(tbl["header_columns"][ci]) if ci < len(tbl["header_columns"]) else f"Cột {ci+1}"
                    warnings.append({
                        "type": "MAU_THUAN_SONG_NGU",
                        "page": pno,
                        "table_id": tbl["table_id"],
                        "row_label": row_label[:90],
                        "column": hdr_name[:50],
                        "en_or_first": biling["en_or_first"],
                        "vn_or_second": biling["vn_or_second"],
                        "detail": f"Lệch giá trị Anh/Việt tại [{row_label[:45]} | {hdr_name[:30]}]: {biling['en_or_first']} vs {biling['vn_or_second']}",
                    })

            for issue in _detect_suspicious_tokens(txt):
                warnings.append({
                    "type": "OCR_NGHI_NGO",
                    "sub_type": issue["kind"],
                    "page": pno,
                    "table_id": tbl["table_id"],
                    "row_label": row_label[:80],
                    "token": issue["token"],
                    "detail": f"[tr. {pno}] {issue['detail']}: `{issue['token']}` tại hàng `{row_label[:45]}`",
                })

        if row_is_sparse_data:
            warnings.append({
                "type": "MERGED_CELL_CROSS_PAGE",
                "page": pno,
                "table_id": tbl["table_id"],
                "row_label": row_label[:90],
                "detail": f"[tr. {pno}] Hàng `{row_label[:55]}` trống toàn bộ cột giá trị trên trang nối (khả năng thừa hưởng ô merge dọc từ trang trước).",
            })

        md_rows.append([_norm_ws(x) for x in texts])

    if md_rows:
        out_lines.append(_build_rows_md(md_rows, col_count))

    # Run deterministic horizontal/vertical sum check on numeric tables
    if role in ("premium_worksheet", "summary_table", "endorsement_roster"):
        _verify_table_math(tbl, warnings)

    tbl["colspan_rows_collapsed"] = dedup_collapsed
    return "\n".join(out_lines)


def _build_rows_md(rows: List[List[str]], cols: int) -> str:
    if not rows:
        return ""
    hdr = rows[0]
    body = rows[1:] if len(rows) > 1 else []
    padded_hdr = (hdr + [""] * max(0, cols - len(hdr)))[:cols]
    return _build_md_table(padded_hdr, body)


def _verify_table_math(tbl: Dict[str, Any], warnings: List[Dict[str, Any]]) -> None:
    """Verify horizontal sum against TOTAL column on summary/premium/endorsement tables."""
    records = tbl["row_records"]
    if len(records) < 2:
        return

    # Find header row containing TOTAL / TỔNG / Adjusted premium
    total_col_idx: Optional[int] = None
    first_val_col = 2 if tbl["role"] == "summary_table" else 1
    for rec in records[:4]:
        for ci, txt in enumerate(rec["texts"]):
            if re.search(r"\b(TOTAL|TỔNG)\b", _norm_ws(txt), flags=re.I) and ci >= first_val_col:
                total_col_idx = ci
                break
        if total_col_idx is not None:
            break

    if total_col_idx is None:
        return

    for rec in records:
        texts = rec["texts"]
        if len(texts) <= total_col_idx:
            continue
        tot_val = _parse_amount(texts[total_col_idx])
        if tot_val is None or abs(tot_val) < 1:
            continue
        # Only sum value columns cleanly between first_val_col .. total_col_idx
        part_vals: List[float] = []
        noisy_cells: List[str] = []
        for ci, txt in enumerate(texts[first_val_col:total_col_idx], start=first_val_col):
            nt = _norm_ws(txt)
            if not nt or nt in ("-", "—", "–", "N/A"):
                continue
            v = _parse_amount(nt)
            if v is None:
                # Rescue trailing number after short OCR artifact prefix (e.g. 'LL 519,354,895')
                m_tail = re.search(r"(\(?\d[\d.,\s]*\d\)?)$", nt)
                v_tail = _parse_amount(m_tail.group(1)) if m_tail else None
                if v_tail is not None and len(nt) - len(m_tail.group(1)) <= 6:
                    part_vals.append(v_tail)
                    noisy_cells.append(f"c{ci}:{nt!r}")
                else:
                    noisy_cells.append(f"c{ci}:{nt!r}")
            else:
                part_vals.append(v)

        if len(part_vals) < 2 and not noisy_cells:
            continue

        row_sum = sum(part_vals)
        diff = abs(tot_val - row_sum)
        # Tolerance of 5 units covers VND rounding across multi-plan totals
        if diff > 5.0 or noisy_cells:
            row_name = " | ".join(_norm_ws(x) for x in texts[:first_val_col] if _norm_ws(x))
            warnings.append({
                "type": "OCR_NGHI_NGO",
                "sub_type": "MATH_ROW_SUM_MISMATCH",
                "page": rec["page"],
                "table_id": tbl["table_id"],
                "row_label": row_name[:80],
                "stated_total": tot_val,
                "computed_sum": row_sum,
                "diff": round(diff, 2),
                "noisy_cells": noisy_cells,
                "detail": (
                    f"[tr. {rec['page']}] Lệch tổng hàng `{row_name[:45]}`: "
                    f"cộng các cột = {row_sum:,.0f}, cột TOTAL ghi = {tot_val:,.0f} (chênh {tot_val - row_sum:,.0f})"
                    + (f" | ô nhiễu: {noisy_cells}" if noisy_cells else "")
                ),
            })


def _summarize_insured_roster(tbl: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact Python summary for giant DSTG / Insured Person tables."""
    records = tbl["row_records"]
    hdr = [_norm_lower(h) for h in tbl["header_columns"]]
    col_stt = next((i for i, h in enumerate(hdr) if "stt" in h or h == "no." or h == "no"), 0)
    col_unit = next((i for i, h in enumerate(hdr) if "unit" in h or "đơn vị" in h or "dơn vi" in h), 1 if len(hdr) > 1 else None)
    col_grp = next((i for i, h in enumerate(hdr) if "group" in h or "nhóm" in h or "nhom" in h), None)
    col_prem = next((i for i, h in enumerate(hdr) if "premium" in h or "phí" in h or "phi" in h), None)

    stts: List[int] = []
    groups: Counter[str] = Counter()
    units: Counter[str] = Counter()
    prem_sum = 0.0
    prem_cnt = 0
    data_rows = 0
    subtotal_skipped = 0
    subtotal_label_re = re.compile(r"^(?:total|sub[- ]?total|grand total|tổng(?:\s+cộng)?|cộng)\s*:?$", re.IGNORECASE)

    for rec in records:
        t = rec["texts"]
        if not t or (col_stt < len(t) and re.search(r"stt|no\.|unit", _norm_lower(t[col_stt]))):
            continue
        stt_val = _norm_ws(t[col_stt]) if col_stt < len(t) else ""
        grp_val = _norm_ws(t[col_grp]) if (col_grp is not None and col_grp < len(t)) else ""
        unit_val = _norm_ws(t[col_unit]) if (col_unit is not None and col_unit < len(t)) else ""
        # Skip blank-metadata or standalone-label subtotal rows so entity subtotals are not double-counted
        if not stt_val and (
            (not grp_val and not unit_val)
            or any(subtotal_label_re.match(_norm_ws(c)) for c in t if _norm_ws(c))
        ):
            subtotal_skipped += 1
            continue
        if stt_val.isdigit():
            stts.append(int(stt_val))
        if grp_val and "group" not in grp_val.lower():
            groups[grp_val] += 1
        if unit_val and "unit" not in unit_val.lower():
            units[unit_val] += 1
        if col_prem is not None and col_prem < len(t):
            pv = _parse_amount(t[col_prem])
            if pv is not None and pv > 1000:
                prem_sum += pv
                prem_cnt += 1
        data_rows += 1

    return {
        "total_rows": data_rows,
        "stt_min": min(stts) if stts else None,
        "stt_max": max(stts) if stts else None,
        "groups": dict(groups.most_common(12)),
        "top_units": dict(units.most_common(8)),
        "premium_sum": round(prem_sum, 2),
        "premium_rows_parsed": prem_cnt,
        "subtotal_rows_skipped": subtotal_skipped,
    }


# ---------------------------------------------------------------------------
# Prose / Clause normalization & main orchestrator
# ---------------------------------------------------------------------------

def _split_inline_clauses(text: str) -> str:
    """Split merged numbered clauses ('1. ... 2. ...') cleanly onto separate lines."""
    if not text:
        return ""
    s = _nfc(text)
    # Break before inline " N. Title" when preceded by sentence end / space
    s = re.sub(r"(?<=[\.;:])\s+(?=\d{1,2}\.\s+[A-ZÀ-ỸĐ])", "\n", s)
    return s


def _collect_prose_and_rescued_grids(
    raw_ocr: Dict[str, Any],
    warnings: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Walk document blocks cleanly, skip noise banners/footers, rescue flattened grids via bbox."""
    prose_items: List[Dict[str, Any]] = []
    rescued_tables: List[Dict[str, Any]] = []

    for page in raw_ocr.get("pages") or []:
        pno = int(page.get("page_number") or 0)
        doc = page.get("document")
        if not doc:
            txt = _nfc(page.get("markdown") or page.get("text") or "").strip()
            if txt:
                prose_items.append({"page": pno, "role": "page_markdown", "section_path": [], "text": txt})
            continue

        blocks = doc.get("blocks") or []
        tables_on_page = [b["table"] for b in blocks if b.get("type") == "table" and isinstance(b.get("table"), dict)]
        adj_tbl = tables_on_page[0] if tables_on_page else None

        non_table_run: List[Dict[str, Any]] = []

        def flush_run(next_table: Optional[Dict[str, Any]]) -> None:
            if not non_table_run:
                return
            grid = _reconstruct_flattened_run(non_table_run, pno, adjacent_table=next_table or adj_tbl)
            if grid:
                rescued_tables.append(grid)
                warnings.append({
                    "type": "FLATTENED_GRID_RESCUED",
                    "page": pno,
                    "detail": f"[tr. {pno}] Đã dựng lại bảng dàn phẳng gồm {len(grid['rows'])} hàng từ tọa độ bbox.",
                })
                if grid["pre_notes"]:
                    prose_items.append({
                        "page": pno,
                        "role": "subheading",
                        "section_path": non_table_run[0].get("section_path") or [],
                        "text": "\n".join(grid["pre_notes"]),
                    })
                prose_items.append({
                    "page": pno,
                    "role": "rescued_table",
                    "section_path": non_table_run[-1].get("section_path") or [],
                    "text": f"#### Bảng quyền lợi dựng từ bbox [tr. {pno}]\n{grid['markdown']}",
                })
            else:
                for b in non_table_run:
                    txt = _split_inline_clauses(_norm_ws(b.get("display_text") or b.get("text") or ""))
                    if not txt:
                        continue
                    for issue in _detect_suspicious_tokens(txt):
                        warnings.append({
                            "type": "OCR_NGHI_NGO",
                            "sub_type": issue["kind"],
                            "page": pno,
                            "token": issue["token"],
                            "detail": f"[tr. {pno}] {issue['detail']}: `{issue['token']}`",
                        })
                    prose_items.append({
                        "page": pno,
                        "role": b.get("display_role") or b.get("type") or "paragraph",
                        "section_path": list(b.get("section_path") or []),
                        "text": txt,
                    })
            non_table_run.clear()

        for b in blocks:
            if b.get("table_banner") or b.get("running_artifact") or b.get("type") in ("header", "footer"):
                continue
            if b.get("type") == "table":
                flush_run(b.get("table"))
                continue
            non_table_run.append(b)
        flush_run(None)

    return prose_items, rescued_tables


def _assign_bucket(text: str, section_path: List[str], doc_kind: str) -> str:
    joined = (_norm_lower(" ".join(section_path)) + " " + _norm_lower(text[:240]))
    if any(k in joined for k in ("summat", "summary", "premium", "phần vi", "part vi", "phần ix", "part ix", "bảng tính phí", "tổng phí", "thanh toán phí", "payment warranty")):
        return "financial_and_summary"
    if any(k in joined for k in ("part vii", "phần vii", "loại trừ", "excluded", "black list", "part iv", "phần iv", "additional clause", "điều khoản bổ sung", "điều 11", "loại trừ chung")):
        return "clauses_and_exclusions"
    if any(k in joined for k in ("part v", "phần v", "phụ lục 1", "benefit table", "bảng quyền lợi", "rescued_table", "nha khoa", "thai sản", "ngoại trú", "nội trú")):
        return "benefit_tables"
    return "schedule_and_eligibility"


def _audit_global_ocr_flags(raw_ocr: Dict[str, Any], warnings: List[Dict[str, Any]]) -> None:
    """Ingest coverage_check and critical review[] flags from ocr_pro root JSON."""
    cov = raw_ocr.get("coverage_check") or {}
    unassigned = int(cov.get("unassigned_char_count") or 0)
    ratio = cov.get("coverage_ratio")
    if unassigned != 0 or (ratio is not None and ratio != 1.0):
        warnings.append({
            "type": "OCR_COVERAGE_WARNING",
            "unassigned_char_count": unassigned,
            "coverage_ratio": ratio,
            "detail": f"coverage_ratio={ratio}, unassigned_char_count={unassigned} — cần kiểm tra lại ký tự thiếu/trùng ở bản OCR.",
        })

    for rev in raw_ocr.get("review") or []:
        flags = rev.get("flags") or []
        pno = rev.get("page")
        loc_id = rev.get("table_id") or rev.get("block_id")
        for fl in flags:
            fl_str = str(fl)
            if fl_str.startswith("low_ocr_conf:"):
                conf = float(fl_str.split(":", 1)[1])
                if conf < 0.72:
                    warnings.append({
                        "type": "LOW_OCR_CONF",
                        "page": pno,
                        "table_id": rev.get("table_id"),
                        "confidence": conf,
                        "detail": f"[tr. {pno}] Độ tin cậy OCR thấp ({conf:.2f}) tại {loc_id}",
                    })
            elif "restored_from_noise" in fl_str or "noise_overlap" in fl_str:
                warnings.append({
                    "type": "OCR_NGHI_NGO",
                    "page": pno,
                    "table_id": rev.get("table_id"),
                    "detail": f"[tr. {pno}] Khối/ô dính dấu đỏ hoặc vết nhiễu ({fl_str}) tại {loc_id}",
                })
            elif fl_str.startswith(("ocr_confusion:", "malformed_number:")):
                is_mal = fl_str.startswith("malformed_number:")
                parts = fl_str.split(":")
                tok = parts[-1].strip().strip("'\"")
                warnings.append({
                    "type": "OCR_NGHI_NGO",
                    "sub_type": "MALFORMED_MONEY_GROUP" if is_mal else "OCR_CONFUSION",
                    "page": pno,
                    "table_id": rev.get("table_id"),
                    "token": tok,
                    "detail": (
                        f"[tr. {pno}] {'Nhóm số/tiền bất thường' if is_mal else 'Ký tự OCR dễ nhầm chữ/số'}: "
                        f"`{tok}` tại {loc_id}"
                    ),
                })
            elif fl_str.startswith("math_row_sum_mismatch:"):
                warnings.append({
                    "type": "OCR_NGHI_NGO",
                    "sub_type": "MATH_ROW_SUM_MISMATCH",
                    "page": pno,
                    "table_id": rev.get("table_id"),
                    "detail": f"[tr. {pno}] Lệch kiểm toán cộng ngang từ ocr_pro tại {loc_id}: {fl_str}",
                })
            elif fl_str == "cross_page_rowspan_empty":
                warnings.append({
                    "type": "MERGED_CELL_CROSS_PAGE",
                    "page": pno,
                    "table_id": rev.get("table_id"),
                    "detail": f"[tr. {pno}] Hàng bảng nối trang có các cột giá trị trống (merge dọc từ trang trước) tại {loc_id}",
                })
            elif fl_str.startswith("bad_number:"):
                val_txt = fl_str.split(":", 2)[-1].strip().strip("'\"")
                norm_val = _norm_ws(val_txt)
                # Keep corrupted numeric/unit values (e.g. '3.373.45S', '6.,121,423', '299 davs'); skip clean header codes ('MNG1', 'Vùng 1') & dates
                is_hdr_code = bool(re.fullmatch(r"[A-Za-zÀ-ỹĐđ\-]+\s*\d{1,3}", norm_val))
                is_clean_date = bool(re.match(r"^\d{1,2}/\d{1,2}/\d{2,4}", norm_val))
                if any(ch.isdigit() for ch in norm_val) and not is_hdr_code and not is_clean_date:
                    warnings.append({
                        "type": "OCR_NGHI_NGO",
                        "sub_type": "BAD_NUMBER",
                        "page": pno,
                        "table_id": rev.get("table_id"),
                        "token": val_txt,
                        "detail": f"[tr. {pno}] Giá trị cột số bất thường tại {loc_id}: `{norm_val}`",
                    })


def preprocess_ocr_result(raw_ocr: Dict[str, Any], source_name: str = "") -> Dict[str, Any]:
    """Transform raw ocr_pro output into normalized, audited, Qwen3.8-ready contract sections."""
    classification = classify_contract(raw_ocr, source_name=source_name)
    warnings: List[Dict[str, Any]] = []
    _audit_global_ocr_flags(raw_ocr, warnings)

    tables, cleanup_notes = _collect_logical_tables(raw_ocr)
    prose_items, rescued_tables = _collect_prose_and_rescued_grids(raw_ocr, warnings)

    buckets: Dict[str, List[str]] = {
        "schedule_and_eligibility": [],
        "clauses_and_exclusions": [],
        "benefit_tables": [],
        "financial_and_summary": [],
    }

    # Place prose blocks cleanly tagged by [tr. X]
    seen_prose_keys: set[Tuple[int, str]] = set()
    for item in prose_items:
        pno = int(item["page"])
        txt = item["text"].strip()
        if not txt:
            continue
        key = (pno, _norm_lower(txt))
        if key in seen_prose_keys:
            continue
        seen_prose_keys.add(key)
        bucket = "benefit_tables" if item["role"] == "rescued_table" else _assign_bucket(
            txt, item["section_path"], classification["doc_kind"]
        )
        prefix = f"[tr. {pno}] " if item["role"] != "rescued_table" and item["role"] != "page_markdown" else ""
        buckets[bucket].append(f"{prefix}{txt}")

    # Place audited & formatted logical tables into corresponding buckets
    tables_meta: List[Dict[str, Any]] = []
    for tbl in tables:
        md_block = _format_and_audit_table(tbl, warnings)
        role = tbl["role"]
        if role == "benefit_table":
            target = "benefit_tables"
        elif role in ("premium_worksheet", "summary_table", "insured_roster", "endorsement_roster"):
            target = "financial_and_summary"
        elif role == "excluded_providers":
            target = "clauses_and_exclusions"
        else:
            target = "schedule_and_eligibility"
        buckets[target].append(md_block)
        meta_entry: Dict[str, Any] = {
            "table_id": tbl["table_id"],
            "role": role,
            "pages": tbl["pages"],
            "rows": len(tbl["row_records"]),
            "colspan_collapsed": tbl.get("colspan_rows_collapsed", 0),
        }
        if "roster_stats" in tbl:
            meta_entry["roster_stats"] = tbl["roster_stats"]
        tables_meta.append(meta_entry)

    # Deduplicate warnings cleanly (prefer local row-labeled warnings over generic review[] mirrors)
    dedup_warnings: List[Dict[str, Any]] = []
    seen_warn_keys: set[Tuple[Any, ...]] = set()
    # Order local structured table/prose warnings first when identical (page, token/sub_type)
    ordered_warnings = sorted(
        warnings,
        key=lambda w: 1 if "tại tbl_" in str(w.get("detail", "")) or "từ ocr_pro" in str(w.get("detail", "")) else 0,
    )
    for w in ordered_warnings:
        d = w.get("detail", "")
        wtype = w.get("type")
        sub = w.get("sub_type")
        pno = w.get("page")
        tok = w.get("token")
        if tok and sub in ("MALFORMED_MONEY_GROUP", "OCR_SUFFIX_DIGIT", "OCR_CONFUSION"):
            norm_sub = "OCR_CONFUSION_GROUP" if sub in ("OCR_SUFFIX_DIGIT", "OCR_CONFUSION") else sub
            key: Tuple[Any, ...] = (wtype, norm_sub, pno, _norm_ws(str(tok)))
        elif wtype == "MERGED_CELL_CROSS_PAGE" and w.get("table_id"):
            # Suppress redundant table-level cross_page_rowspan_empty mirror when row-level warning already exists on same page
            if w.get("row_label"):
                key = ("detail", d)
            else:
                key = ("rowspan_page", pno, w.get("table_id"))
        elif sub == "MATH_ROW_SUM_MISMATCH":
            if w.get("row_label"):
                seen_warn_keys.add(("math_table", pno, w.get("table_id")))
                key = ("detail", d)
            elif ("math_table", pno, w.get("table_id")) in seen_warn_keys:
                continue
            else:
                key = ("detail", d)
        else:
            key = ("detail", d)
        if key not in seen_warn_keys:
            if wtype == "MERGED_CELL_CROSS_PAGE" and w.get("row_label") and w.get("table_id"):
                seen_warn_keys.add(("rowspan_page", pno, w.get("table_id")))
            seen_warn_keys.add(key)
            dedup_warnings.append(w)

    sections_md = {k: "\n\n".join(v).strip() for k, v in buckets.items()}
    raw_md = raw_ocr.get("markdown") or raw_ocr.get("full_text") or ""
    clean_chars = sum(len(v) for v in sections_md.values())

    return {
        "classification": classification,
        "sections": sections_md,
        "tables_summary": tables_meta,
        "rescued_tables_count": len(rescued_tables),
        "cleanup_notes": cleanup_notes,
        "warnings": dedup_warnings,
        "stats": {
            "raw_markdown_chars": len(raw_md),
            "cleaned_chars": clean_chars,
            "token_saving_pct": round((1.0 - clean_chars / len(raw_md)) * 100.0, 1) if raw_md else 0.0,
            "logical_tables_count": len(tables_meta),
            "warnings_count": len(dedup_warnings),
        },
    }
