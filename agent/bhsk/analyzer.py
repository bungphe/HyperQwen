"""Multi-pass BHSK contract analyzer powered by local Qwen3.8 + Stage-1 OCR audit."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..client import QwenClient
from .ocr_client import BhskOcrClient
from .postprocess import preprocess_ocr_result

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "bhsk_ocr"
CHUNK_CHAR_LIMIT = 75_000
CHUNK_OVERLAP_CHARS = 2_000

ANALYZER_SYSTEM_PROMPT = (
    "Bạn là chuyên gia thẩm định hợp đồng Bảo hiểm Sức khỏe (BHSK) Bảo Việt chạy trên Qwen3.8-27B cục bộ.\n"
    "QUY TẮC ĐỌC HIỂU BẮT BUỘC:\n"
    "1. CHỈ sử dụng dữ liệu có thật trong văn bản đã hậu kỳ được cung cấp; tuyệt đối KHÔNG bịa số, KHÔNG tự suy diễn ký hiệu không định nghĩa trong văn bản (ví dụ DA0-DA3) và KHÔNG áp quy tắc từ hợp đồng mẫu khác nếu văn bản này không ghi.\n"
    "2. Mục nào không tìm thấy trong văn bản phải ghi rõ 'KHÔNG_CÓ_TRONG_TÀI_LIỆU'.\n"
    "3. Đối chiếu đầy đủ mọi cột nhóm đối tượng, ghi chú trong ngoặc, giới hạn phụ (sub-limit), thời gian chờ, ngoại lệ ('trừ khi', 'loại trừ', 'không áp dụng') và đồng chi trả.\n"
    "4. Nếu ô hoặc điều khoản mang song song 2 giá trị Anh/Việt khác nhau hoặc có cảnh báo [MAU_THUAN_SONG_NGU] / [OCR_NGHI_NGO], KHÔNG tự chọn một bên — phải giữ cả hai giá trị và ghi chú 'Cần người kiểm tra xác nhận'.\n"
    "5. Mọi mục trích xuất đều phải kèm nguồn `[tr. X | tên mục/bảng]`, xuất trích dẫn dẫn chứng TRƯỚC khi tổng hợp kết luận.\n"
    "6. Luôn trả về DUY NHẤT một JSON object hợp lệ đúng schema yêu cầu."
)


def _extract_json_object(raw: str) -> Dict[str, Any]:
    cleaned = raw.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0]
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        cleaned = m.group(0)
    cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Attempt common LLM JSON cleanup: trailing commas before } or ]
        repaired = re.sub(r",\s*([}\]])", r"\1", cleaned)
        return json.loads(repaired)


def _chunk_text_preserving_pages(text: str, limit: int = CHUNK_CHAR_LIMIT, overlap: int = CHUNK_OVERLAP_CHARS) -> List[str]:
    if len(text) <= limit:
        return [text] if text.strip() else []
    chunks: List[str] = []
    start = 0
    total = len(text)
    while start < total:
        end = min(total, start + limit)
        if end < total:
            split_pos = text.rfind("\n\n", start + limit // 2, end)
            if split_pos > start:
                end = split_pos + 2
        chunks.append(text[start:end])
        if end >= total:
            break
        start = max(start + 1, end - overlap)
    return chunks


def _build_pass1_prompt(doc_meta: Dict[str, Any], text: str, part_info: str = "") -> str:
    header = f" ({part_info})" if part_info else ""
    return (
        f"NHIỆM VỤ PASS 1{header}: Trích xuất THÔNG TIN CHUNG, ĐIỀU KIỆN THAM GIA, THỜI GIAN CHỜ, "
        f"TĂNG/GIẢM NĐBH & ĐIỀU KHOẢN BỔ SUNG/LOẠI TRỪ từ phần văn bản BHSK sau.\n"
        f"Phân loại sơ bộ (Stage 1): {json.dumps(doc_meta, ensure_ascii=False)}\n\n"
        "Trả về DUY NHẤT JSON object theo đúng cấu trúc khóa sau (mảng tối đa 25 phần tử quan trọng nhất):\n"
        "{\n"
        '  "danh_sach_trich_dan_then_chot": [{"noi_dung": "câu trích nguyên văn ngắn <= 220 ký tự", "nguon": "tr. X | mục"}],\n'
        '  "thong_tin_chung": {\n'
        '    "ben_mua_bao_hiem": "...", "cong_ty_bao_hiem": "...", "moi_gioi": "...", "so_hop_dong": "...",\n'
        '    "loai_hinh_bao_hiem": "...", "thoi_han_bao_hiem": "...", "don_vi_tien_te": "...",\n'
        '    "quy_tac_ap_dung": "...", "ngon_ngu_uu_tien": "...", "thu_tu_uu_tien_tai_lieu": "...", "nguon": "tr. ..."\n'
        "  },\n"
        '  "dieu_kien_tham_gia": {\n'
        '    "do_tuoi_nhan_vien": "...", "do_tuoi_nguoi_than": "...", "tai_tuc_toi_da": "...",\n'
        '    "phu_phi_tuoi": "...", "suc_khoe_loai_tru_ban_dau": "...", "cu_tru_va_nuoc_ngoai": "...",\n'
        '    "quy_dinh_ung_thu": "...", "benh_co_san_va_benh_dac_biet": "...", "nguon": "tr. ..."\n'
        "  },\n"
        '  "thoi_gian_cho": [{"doi_tuong_hoac_pham_vi": "...", "so_ngay_cho": "...", "ngoai_le_mien_cho": "...", "nguon": "tr. ..."}],\n'
        '  "tang_giam_va_sdbs": {\n'
        '    "han_khai_bao_va_hieu_luc": "...", "phuong_phap_tinh_phi_tang": "...",\n'
        '    "dieu_kien_hoan_phi_giam": "...", "chuyen_cap_nang_ha": "...",\n'
        '    "nguong_luong_stbh_tu_dong": "...", "sai_so_2_phan_tram": "...",\n'
        '    "han_thanh_toan_va_huy_hd": "...", "nguon": "tr. ..."\n'
        "  },\n"
        '  "dieu_khoan_bo_sung_va_loai_tru": {\n'
        '    "dieu_khoan_noi_bat": [{"ten": "...", "tom_tat": "...", "gioi_han_ty_le": "...", "nguon": "tr. ..."}],\n'
        '    "quy_trinh_boi_thuong_va_bao_lanh": "...",\n'
        '    "diem_loai_tru_va_csyt_khong_chi_tra": [{"noi_dung": "...", "nguon": "tr. ..."}]\n'
        "  }\n"
        "}\n\n"
        f"--- VĂN BẢN ĐÃ HẬU KỲ ---\n{text}"
    )


def _build_pass2_prompt(doc_meta: Dict[str, Any], text: str, warnings: List[Dict[str, Any]], part_info: str = "") -> str:
    header = f" ({part_info})" if part_info else ""
    compact_warnings = [w.get("detail") for w in warnings[:25]]
    return (
        f"NHIỆM VỤ PASS 2{header}: Trích xuất MA TRẬN QUYỀN LỢI, GIỚI HẠN PHỤ, ĐỒNG CHI TRẢ, BẢNG PHÍ & BẢNG TỔNG HỢP.\n"
        f"Phân loại sơ bộ (Stage 1): {json.dumps(doc_meta, ensure_ascii=False)}\n"
        f"Cảnh báo OCR/Toán học/Song ngữ phát hiện ở Stage 1: {json.dumps(compact_warnings, ensure_ascii=False)}\n\n"
        "Trả về DUY NHẤT JSON object theo đúng cấu trúc khóa sau (nếu bản Anh–Việt mâu thuẫn hoặc số bị OCR nghi ngờ, giữ nguyên CẢ HAI giá trị và ghi vào muc_can_xac_nhan):\n"
        "{\n"
        '  "nhom_doi_tuong": ["tên từng cột nhóm/chương trình đúng như trong bảng"],\n'
        '  "bang_quyen_loi_tom_tat": [\n'
        '    {\n'
        '      "nhom_muc": "Tai nạn | Sinh mạng | Nội trú | Ngoại trú | Thai sản | Nha khoa | Khác",\n'
        '      "ten_quyen_loi": "Tối đa 22 mục chính/sub-limit quan trọng nhất (súc tích)",\n'
        '      "muc_theo_nhom": {"<Tên nhóm ngắn>": "<Giá trị + ghi chú/sub-limit ngắn>"},\n'
        '      "dong_chi_tra": "...",\n'
        '      "nguon": "tr. X | bảng ..."\n'
        "    }\n"
        "  ],\n"
        '  "tai_chinh_va_bang_phi": {\n'
        '    "tong_so_ndbh": "...", "tong_quy_luong": "...", "tong_phi_hop_dong": "...",\n'
        '    "giam_phi_hoac_chiet_khau": "...",\n'
        '    "chi_tiet_theo_nhom_don_vi": [{"ten": "...", "so_ndbh": "...", "stbh_hoac_ty_le": "...", "phi_bh": "...", "nguon": "tr. ..."}]\n'
        "  },\n"
        '  "muc_can_xac_nhan": [\n'
        '    {"loai": "MAU_THUAN_SONG_NGU | OCR_NGHI_NGO | MERGED_CELL | KHAC", "mo_ta": "...", "gia_tri_1": "...", "gia_tri_2": "...", "nguon": "tr. ..."}\n'
        "  ]\n"
        "}\n\n"
        f"--- BẢNG QUYỀN LỢI & TÀI CHÍNH ĐÃ HẬU KỲ ---\n{text}"
    )


def _render_markdown_report(result: Dict[str, Any]) -> str:
    """Render deterministic, human-readable Markdown audit report strictly from verified JSON + Stage-1 audit."""
    meta = result["classification"]
    stats = result["preprocess_stats"]
    p1 = result.get("pass1_general_and_rules") or {}
    p2 = result.get("pass2_benefits_and_financials") or {}
    p3 = result.get("pass3_risk_synthesis") or {}
    warnings = result.get("stage1_warnings") or []

    lines: List[str] = [
        f"# Báo cáo Đọc hiểu & Thẩm định Hợp đồng BHSK (`{meta.get('family_code')}` / `{meta.get('doc_kind')}`)",
        "",
        f"- **Quy tắc nền nhận diện:** `{meta.get('rule_base')}` | **Ngôn ngữ:** `{meta.get('language_mode')}` | **Tổng trang:** `{meta.get('total_pages')}`",
        f"- **Số hợp đồng (sơ bộ):** `{meta.get('policy_no_candidate') or 'Chưa thấy rõ ở trang đầu'}`",
        f"- **Thống kê tiền xử lý OCR (`ocr_pro`):** `{stats.get('raw_markdown_chars', 0):,}` -> `{stats.get('cleaned_chars', 0):,}` ký tự (giảm `{stats.get('token_saving_pct', 0)}%`), `{stats.get('logical_tables_count', 0)}` bảng logic, `{len(warnings)}` cảnh báo kiểm định.",
        "",
    ]

    # Section 0: Urgent human verification alerts FIRST
    lines.append("## 1. Danh sách Cần người kiểm tra xác nhận (Cảnh báo Song ngữ / OCR / Toán học)")
    high_pri = [w for w in warnings if w.get("type") != "LOW_OCR_CONF"]
    low_conf = [w for w in warnings if w.get("type") == "LOW_OCR_CONF"]
    if high_pri or p2.get("muc_can_xac_nhan"):
        for w in high_pri[:30]:
            lines.append(f"- **[{w.get('type')}]** {w.get('detail')}")
        for m in (p2.get("muc_can_xac_nhan") or [])[:15]:
            lines.append(
                f"- **[{m.get('loai', 'LƯU Ý')}]** {m.get('mo_ta')} "
                f"(Giá trị 1: `{m.get('gia_tri_1')}` | Giá trị 2: `{m.get('gia_tri_2')}` — `{m.get('nguon')}`)"
            )
    else:
        lines.append("- Không phát hiện mâu thuẫn song ngữ, sai số tổng ngang hoặc lỗi số OCR nghiêm trọng ở tầng kiểm định.")
    if low_conf:
        pages_low = sorted({int(w["page"]) for w in low_conf if w.get("page")})
        lines.append(f"- **[LOW_OCR_CONF]** Độ tin cậy OCR thấp (< 0.72) ở `{len(low_conf)}` khối thuộc các trang: `{pages_low[:20]}`.")

    # Section 2: General & Eligibility
    ttc = p1.get("thong_tin_chung") or {}
    dktg = p1.get("dieu_kien_tham_gia") or {}
    tgsdbs = p1.get("tang_giam_va_sdbs") or {}
    lines.extend(["", "## 2. Thông tin chung & Điều kiện tham gia"])
    if ttc:
        for k, label in [
            ("ben_mua_bao_hiem", "Bên mua bảo hiểm"),
            ("cong_ty_bao_hiem", "Công ty bảo hiểm"),
            ("moi_gioi", "Môi giới bảo hiểm"),
            ("so_hop_dong", "Số hợp đồng"),
            ("thoi_han_bao_hiem", "Thời hạn bảo hiểm"),
            ("quy_tac_ap_dung", "Quy tắc áp dụng"),
            ("ngon_ngu_uu_tien", "Ngôn ngữ ưu tiên"),
            ("thu_tu_uu_tien_tai_lieu", "Thứ tự ưu tiên tài liệu"),
        ]:
            if ttc.get(k):
                lines.append(f"- **{label}:** {ttc[k]}")
        if ttc.get("nguon"):
            lines.append(f"- *Nguồn:* `{ttc['nguon']}`")

    if dktg:
        lines.append("\n### Điều kiện tham gia & Thời gian chờ")
        for k, label in [
            ("do_tuoi_nhan_vien", "Độ tuổi nhân viên"),
            ("do_tuoi_nguoi_than", "Độ tuổi người thân"),
            ("tai_tuc_toi_da", "Giới hạn tái tục"),
            ("phu_phi_tuoi", "Phụ phí theo tuổi"),
            ("suc_khoe_loai_tru_ban_dau", "Loại trừ sức khỏe ban đầu"),
            ("cu_tru_va_nuoc_ngoai", "Cư trú & thời gian rời Việt Nam"),
            ("quy_dinh_ung_thu", "Điều khoản ung thư"),
            ("benh_co_san_va_benh_dac_biet", "Bệnh có sẵn / Bệnh đặc biệt"),
        ]:
            if dktg.get(k):
                lines.append(f"- **{label}:** {dktg[k]}")
    if p1.get("thoi_gian_cho"):
        lines.append("\n| Đối tượng / Phạm vi | Số ngày chờ | Ngoại lệ / Miễn chờ | Nguồn |")
        lines.append("|---|---|---|---|")
        for item in p1["thoi_gian_cho"][:20]:
            lines.append(
                f"| {item.get('doi_tuong_hoac_pham_vi', '')} | {item.get('so_ngay_cho', '')} | "
                f"{item.get('ngoai_le_mien_cho', '')} | `{item.get('nguon', '')}` |"
            )

    # Section 3: Benefits & Financials
    lines.extend(["", "## 3. Tổng hợp Quyền lợi Bảo hiểm & Tài chính"])
    if p2.get("nhom_doi_tuong"):
        lines.append(f"- **Các nhóm / chương trình nhận diện:** `{', '.join(str(x) for x in p2['nhom_doi_tuong'])}`")
    if p2.get("bang_quyen_loi_tom_tat"):
        lines.append("\n| Nhóm mục | Quyền lợi | Mức theo nhóm & Ghi chú / Sub-limit | Đồng chi trả | Nguồn |")
        lines.append("|---|---|---|---|---|")
        for b in p2["bang_quyen_loi_tom_tat"][:35]:
            raw_map = b.get("muc_theo_nhom")
            if isinstance(raw_map, dict):
                per_grp = "; ".join(f"**{k}**: {v}" for k, v in raw_map.items())
            elif isinstance(raw_map, list):
                per_grp = "; ".join(
                    f"**{g.get('nhom')}**: {g.get('gia_tri')}"
                    + (f" ({g['ghi_chu_hoac_sub_limit']})" if g.get("ghi_chu_hoac_sub_limit") else "")
                    for g in raw_map
                )
            else:
                per_grp = str(raw_map or "")
            lines.append(
                f"| {b.get('nhom_muc', '')} | {b.get('ten_quyen_loi', '')} | "
                f"{per_grp.replace('|', '/')} | {b.get('dong_chi_tra', '')} | `{b.get('nguon', '')}` |"
            )

    tc = p2.get("tai_chinh_va_bang_phi") or {}
    if tc:
        lines.extend([
            "",
            "### Số liệu Phí & Nhân sự tổng hợp",
            f"- **Tổng số NĐBH:** {tc.get('tong_so_ndbh', 'KHÔNG_CÓ_TRONG_TÀI_LIỆU')} | **Tổng quỹ lương:** {tc.get('tong_quy_luong', 'KHÔNG_CÓ_TRONG_TÀI_LIỆU')} | **Tổng phí HĐ:** {tc.get('tong_phi_hop_dong', 'KHÔNG_CÓ_TRONG_TÀI_LIỆU')}",
        ])
        if tc.get("giam_phi_hoac_chiet_khau"):
            lines.append(f"- **Giảm phí / Chiết khấu:** {tc['giam_phi_hoac_chiet_khau']}")
        for row in (tc.get("chi_tiet_theo_nhom_don_vi") or [])[:20]:
            lines.append(
                f"  - `{row.get('ten')}`: NĐBH=`{row.get('so_ndbh')}`, Phí=`{row.get('phi_bh')}`, STBH/Tỷ lệ=`{row.get('stbh_hoac_ty_le')}` (`{row.get('nguon')}`)"
            )

    # Roster Python digest if any
    roster_tables = [t for t in result.get("tables_summary", []) if "roster_stats" in t]
    for rt in roster_tables:
        rs = rt["roster_stats"]
        lines.extend([
            "",
            f"### Thống kê Python trên Bảng Danh sách NĐBH (`{rt['table_id']}`)",
            f"- Dòng dữ liệu: **{rs['total_rows']}** (STT `{rs['stt_min']}..{rs['stt_max']}`), Nhóm: `{rs['groups']}`, Tổng phí cột cộng thẳng: `{rs['premium_sum']:,.0f}` VNĐ.",
        ])

    # Section 4: Mid-term SDBS & Additional Clauses
    lines.extend(["", "## 4. Quy tắc Tăng/Giảm (SĐBS), Thanh toán Phí & Điều khoản Nổi bật"])
    if tgsdbs:
        for k, label in [
            ("han_khai_bao_va_hieu_luc", "Hạn khai báo & ngày hiệu lực"),
            ("phuong_phap_tinh_phi_tang", "Tính phí tăng mới"),
            ("dieu_kien_hoan_phi_giam", "Giảm người & hoàn phí"),
            ("chuyen_cap_nang_ha", "Chuyển cấp (nâng/hạ)"),
            ("nguong_luong_stbh_tu_dong", "Ngưỡng lương / STBH tự động"),
            ("sai_so_2_phan_tram", "Quy định sai số 2%"),
            ("han_thanh_toan_va_huy_hd", "Hạn thanh toán phí & hủy HĐ"),
        ]:
            if tgsdbs.get(k):
                lines.append(f"- **{label}:** {tgsdbs[k]}")
    dkl = p1.get("dieu_khoan_bo_sung_va_loai_tru") or {}
    for cl in (dkl.get("dieu_khoan_noi_bat") or [])[:20]:
        lines.append(f"- **{cl.get('ten')}** ({cl.get('gioi_han_ty_le', '')}): {cl.get('tom_tat')} [`{cl.get('nguon')}`]")
    if dkl.get("diem_loai_tru_va_csyt_khong_chi_tra"):
        lines.append("\n### Điểm loại trừ & CSYT không chi trả đáng chú ý")
        for ex in dkl["diem_loai_tru_va_csyt_khong_chi_tra"][:15]:
            lines.append(f"- {ex.get('noi_dung')} [`{ex.get('nguon')}`]")

    # Section 5: Risk Synthesis
    if p3:
        lines.extend(["", "## 5. Đánh giá Rủi ro Vận hành & Khuyến nghị Xử lý"])
        if p3.get("tom_tat_dieu_hanh"):
            lines.append(p3["tom_tat_dieu_hanh"])
        for rk in p3.get("diem_rui_ro_chinh") or []:
            lines.append(f"- **{rk.get('muc_do', 'LƯU Ý')}**: {rk.get('noi_dung')} (`{rk.get('nguon', '')}`)")

    return "\n".join(lines).strip() + "\n"


class BhskContractAnalyzer:
    """Orchestrates ocr_pro -> Stage-1 audit -> multi-pass Qwen3.8 JSON extraction -> Markdown report."""

    def __init__(
        self,
        qwen_client: Optional[QwenClient] = None,
        ocr_client: Optional[BhskOcrClient] = None,
        cache_dir: Optional[str | Path] = None,
    ):
        self.qwen_client = qwen_client or QwenClient(timeout=240)
        self.ocr_client = ocr_client or BhskOcrClient()
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR

    def _call_json_pass(
        self,
        user_prompt: str,
        reasoning_effort: str = "medium",
        thinking_budget: int = 2048,
    ) -> Tuple[Dict[str, Any], int]:
        """Execute one grounded JSON completion pass with automatic length retry."""
        total_tokens = 0
        last_err: Optional[Exception] = None
        attempts = [
            (6144, 0.6),
            (8192, 0.2),
            (8192, 0.0),
        ]
        for idx, (max_out, temp) in enumerate(attempts):
            resp = self.qwen_client.chat(
                messages=[
                    {"role": "system", "content": ANALYZER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temp,
                top_p=0.95 if temp > 0 else 1.0,
                top_k=20 if temp > 0 else 1,
                presence_penalty=0.2 if temp == 0 else 0.5,
                max_tokens=max_out,
                enable_thinking=True if temp > 0 else False,
                reasoning_effort=reasoning_effort if temp > 0 else "none",
                thinking_token_budget=min(thinking_budget, max_out // 2) if temp > 0 else None,
                response_format={"type": "json_object"},
            )
            total_tokens += resp.usage.total_tokens
            if resp.finish_reason == "length" and idx < len(attempts) - 1:
                continue
            if not resp.content.strip():
                last_err = ValueError("Model returned empty content.")
                continue
            try:
                return _extract_json_object(resp.content), total_tokens
            except Exception as exc:
                last_err = exc
                if idx == len(attempts) - 1:
                    raise ValueError(f"Không parse được JSON từ Qwen3.8: {exc}\nRaw: {resp.content[:400]}") from exc
        raise ValueError(f"Pass thất bại: {last_err}")

    def _run_map_reduce(self, chunks: List[str], build_prompt_fn, merge_instruction: str) -> Tuple[Dict[str, Any], int]:
        if not chunks:
            return {}, 0
        if len(chunks) == 1:
            return self._call_json_pass(build_prompt_fn(chunks[0], ""))
        partials: List[Dict[str, Any]] = []
        toks = 0
        for idx, ch in enumerate(chunks, 1):
            part_json, t = self._call_json_pass(build_prompt_fn(ch, f"Phần {idx}/{len(chunks)}"))
            partials.append(part_json)
            toks += t
        merge_prompt = (
            f"{merge_instruction}\n\n"
            "Hãy hợp nhất các JSON từng phần dưới đây thành MỘT JSON object thống nhất theo đúng schema (giữ đầy đủ dẫn chứng, loại bỏ trùng lặp):\n"
            + json.dumps(partials, ensure_ascii=False, indent=2)
        )
        merged, mtok = self._call_json_pass(merge_prompt)
        return merged, toks + mtok

    def inspect_and_prepare(
        self,
        file_path: str | Path,
        pages: Optional[str] = None,
        dpi: int = 200,
    ) -> Dict[str, Any]:
        """Run ocr_pro + Stage-1 structural repair & audit without calling Qwen3.8."""
        raw_ocr, ingest_meta = self.ocr_client.load_or_ocr(
            file_path=file_path,
            pages=pages,
            dpi=dpi,
            cache_dir=self.cache_dir,
        )
        prepared = preprocess_ocr_result(raw_ocr, source_name=Path(file_path).name)
        prepared["ingest_meta"] = ingest_meta
        return prepared

    def analyze(
        self,
        file_path: str | Path,
        pages: Optional[str] = None,
        dpi: int = 200,
        run_llm: bool = True,
        output_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Run complete BHSK contract reading pipeline and optionally persist JSON + Markdown."""
        t0 = time.perf_counter()
        prepared = self.inspect_and_prepare(file_path=file_path, pages=pages, dpi=dpi)
        cls = prepared["classification"]
        secs = prepared["sections"]
        warnings = prepared["warnings"]

        total_llm_tokens = 0
        pass1_res: Dict[str, Any] = {}
        pass2_res: Dict[str, Any] = {}
        pass3_res: Dict[str, Any] = {}

        if run_llm:
            text_p1 = "\n\n".join(
                part for part in (secs.get("schedule_and_eligibility", ""), secs.get("clauses_and_exclusions", "")) if part
            ).strip()
            chunks_p1 = _chunk_text_preserving_pages(text_p1)
            pass1_res, t1 = self._run_map_reduce(
                chunks_p1,
                lambda ch, info: _build_pass1_prompt(cls, ch, info),
                "Hợp nhất kết quả Pass 1 (Thông tin chung, điều kiện tham gia, thời gian chờ, SĐBS, điều khoản bổ sung/loại trừ)",
            )
            total_llm_tokens += t1

            text_p2 = "\n\n".join(
                part for part in (secs.get("benefit_tables", ""), secs.get("financial_and_summary", "")) if part
            ).strip()
            chunks_p2 = _chunk_text_preserving_pages(text_p2)
            pass2_res, t2 = self._run_map_reduce(
                chunks_p2,
                lambda ch, info: _build_pass2_prompt(cls, ch, warnings, info),
                "Hợp nhất kết quả Pass 2 (Ma trận quyền lợi, tài chính/bảng phí, mục cần xác nhận)",
            )
            total_llm_tokens += t2

            # Compact Pass 3 executive risk assessment grounded strictly in Pass 1 + Pass 2 + Stage-1 warnings
            synth_prompt = (
                "NHIỆM VỤ PASS 3: Tổng hợp đánh giá rủi ro nghiệp vụ ngắn gọn từ kết quả đã trích xuất ở Pass 1, Pass 2 và cảnh báo Stage 1.\n"
                "CHỈ nêu nhận định bám sát số liệu đã trích xuất. Trả về JSON:\n"
                '{"tom_tat_dieu_hanh": "2-4 câu tóm tắt hợp đồng & trọng tâm rủi ro", '
                '"diem_rui_ro_chinh": [{"muc_do": "CAO | TRUNG BÌNH | CẦN XÁC NHẬN", "noi_dung": "...", "nguon": "tr. ..."}]}\n\n'
                f"PASS 1: {json.dumps(pass1_res, ensure_ascii=False)[:14000]}\n\n"
                f"PASS 2: {json.dumps(pass2_res, ensure_ascii=False)[:14000]}\n\n"
                f"CẢNH BÁO STAGE 1: {json.dumps([w for w in warnings if w.get('type') != 'LOW_OCR_CONF'][:25], ensure_ascii=False)}"
            )
            pass3_res, t3 = self._call_json_pass(synth_prompt, thinking_budget=1536)
            total_llm_tokens += t3

        result: Dict[str, Any] = {
            "schema_version": "bhsk_contract_reader/1.0",
            "source_file": str(file_path),
            "ingest_meta": prepared["ingest_meta"],
            "classification": cls,
            "preprocess_stats": prepared["stats"],
            "cleanup_notes": prepared["cleanup_notes"],
            "tables_summary": prepared["tables_summary"],
            "stage1_warnings": warnings,
            "pass1_general_and_rules": pass1_res,
            "pass2_benefits_and_financials": pass2_res,
            "pass3_risk_synthesis": pass3_res,
            "llm_tokens_used": total_llm_tokens,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        markdown_report = _render_markdown_report(result)
        result["markdown_report"] = markdown_report

        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            stem = Path(file_path).stem
            json_out = out / f"{stem}_bhsk_extracted.json"
            md_out = out / f"{stem}_bhsk_report.md"
            json_to_save = {k: v for k, v in result.items() if k != "markdown_report"}
            json_out.write_text(json.dumps(json_to_save, ensure_ascii=False, indent=2), encoding="utf-8")
            md_out.write_text(markdown_report, encoding="utf-8")
            result["saved_files"] = {"json": str(json_out), "markdown": str(md_out)}

        return result


def analyze_bhsk_contract_file(
    file_path: str | Path,
    pages: Optional[str] = None,
    dpi: int = 200,
    run_llm: bool = True,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Convenience function to OCR, normalize, audit, and analyze a BHSK contract."""
    return BhskContractAnalyzer().analyze(
        file_path=file_path,
        pages=pages,
        dpi=dpi,
        run_llm=run_llm,
        output_dir=output_dir,
    )
