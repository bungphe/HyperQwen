"""Agent tools exposing bhsk_contract_reader to Qwen3.8 ReAct loops and CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

from ..tools import tool
from .analyzer import BhskContractAnalyzer

_ANALYZER = BhskContractAnalyzer()


def _parse_page_range_set(pages: str) -> Optional[set[int]]:
    if not pages or not pages.strip():
        return None
    out: set[int] = set()
    for part in pages.split(","):
        part = part.strip()
        m = re.match(r"^(\d+)\s*-\s*(\d+)$", part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            for p in range(lo, hi + 1):
                out.add(p)
        elif part.isdigit():
            out.add(int(part))
    return out or None


@tool(
    name="bhsk_inspect_contract",
    description=(
        "Đọc và kiểm định cấu trúc hợp đồng/bản chào/SĐBS Bảo hiểm Sức khỏe (BHSK) bằng ocr_pro (:8005) "
        "+ hậu kỳ Stage-1. Trả về phân loại (6028/9996/ITC/BO/SĐBS), mục lục bảng biểu, thống kê NĐBH "
        "và danh sách cảnh báo mâu thuẫn song ngữ/OCR/toán học."
    ),
)
def bhsk_inspect_contract(file_path: str, pages: str = "", dpi: int = 200) -> Dict[str, Any]:
    """Chạy ocr_pro và chuẩn hóa cấu trúc hợp đồng BHSK, trả về tóm tắt cấu trúc + danh sách cảnh báo."""
    prep = _ANALYZER.inspect_and_prepare(
        file_path=file_path,
        pages=pages or None,
        dpi=int(dpi),
    )
    sections_len = {k: len(v) for k, v in prep["sections"].items()}
    return {
        "classification": prep["classification"],
        "ingest_meta": prep["ingest_meta"],
        "stats": prep["stats"],
        "cleanup_notes": prep["cleanup_notes"],
        "tables_summary": prep["tables_summary"],
        "sections_chars": sections_len,
        "warnings": prep["warnings"][:40],
        "next_step": "Dùng bhsk_read_section(file_path, section=...) để đọc từng phần sạch hoặc bhsk_analyze_contract(file_path) để xuất JSON + Markdown hoàn chỉnh.",
    }


@tool(
    name="bhsk_read_section",
    description=(
        "Đọc nội dung đã làm sạch (khử lặp colspan 6x, ghép bảng gãy, giải mã tọa độ bảng dàn phẳng) của một phần "
        "hợp đồng BHSK: 'schedule_and_eligibility', 'clauses_and_exclusions', 'benefit_tables', "
        "'financial_and_summary', 'warnings', hoặc 'all'."
    ),
)
def bhsk_read_section(
    file_path: str,
    section: str = "benefit_tables",
    pages: str = "",
    max_chars: int = 24000,
) -> str:
    """Đọc nội dung phần hợp đồng BHSK đã qua hậu kỳ Stage-1 (có cắt giới hạn ký tự an toàn)."""
    prep = _ANALYZER.inspect_and_prepare(file_path=file_path, pages=pages or None)
    sec_key = section.strip().lower()
    if sec_key == "warnings":
        return json.dumps(prep["warnings"], ensure_ascii=False, indent=2)[:max_chars]

    secs = prep["sections"]
    if sec_key == "all":
        combined = "\n\n".join(f"=== {k.upper()} ===\n{v}" for k, v in secs.items() if v)
    elif sec_key in secs:
        combined = secs[sec_key]
    else:
        return f"[Error]: section phải thuộc {list(secs.keys()) + ['warnings', 'all']} (nhận '{section}')."

    page_filter = _parse_page_range_set(pages)
    if page_filter and combined:
        kept_blocks = []
        for blk in combined.split("\n\n"):
            nums = [int(n) for n in re.findall(r"(?:tr\.|Page)\s*(\d+)", blk)]
            if not nums or any(n in page_filter for n in nums):
                kept_blocks.append(blk)
        combined = "\n\n".join(kept_blocks)

    if not combined.strip():
        return f"[Info]: Mục '{sec_key}' trống trong tài liệu này."

    cap = max(2000, min(int(max_chars), 48000))
    if len(combined) > cap:
        return combined[:cap] + f"\n\n... [Còn tiếp {len(combined) - cap:,} ký tự; truyền pages='X-Y' để thu hẹp phạm vi trang]"
    return combined


@tool(
    name="bhsk_analyze_contract",
    description=(
        "Chạy trọn bộ pipeline bhsk_contract_reader (ocr_pro + hậu kỳ Stage-1 + trích xuất đa chặng Qwen3.8), "
        "xuất ra 1 JSON chuẩn hóa và 1 báo cáo Markdown thẩm định kèm cảnh báo Cần người kiểm tra xác nhận."
    ),
)
def bhsk_analyze_contract(
    file_path: str,
    output_dir: str = "",
    pages: str = "",
    run_llm: bool = True,
    dpi: int = 200,
) -> Dict[str, Any]:
    """Phân tích toàn diện hợp đồng BHSK thành JSON cấu trúc + Báo cáo Markdown có dẫn chứng trang."""
    out_dir = output_dir.strip() or str(Path(file_path).resolve().parent / "bhsk_output")
    res = _ANALYZER.analyze(
        file_path=file_path,
        pages=pages or None,
        dpi=int(dpi),
        run_llm=bool(run_llm),
        output_dir=out_dir,
    )
    report = res.get("markdown_report", "")
    return {
        "classification": res["classification"],
        "preprocess_stats": res["preprocess_stats"],
        "warnings_count": len(res.get("stage1_warnings", [])),
        "llm_tokens_used": res["llm_tokens_used"],
        "elapsed_seconds": res["elapsed_seconds"],
        "saved_files": res.get("saved_files", {}),
        "markdown_preview": report[:12000] + ("\n... [Xem đầy đủ trong file báo cáo .md]" if len(report) > 12000 else ""),
    }
