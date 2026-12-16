"""Bộ công cụ chuẩn của Qwen3.8-27B Offline Agent.

Tách bạch rõ 2 hồ sơ an toàn:
- PRODUCTION_SKILLS (mặc định cho BUILTIN_SKILLS): 100% chỉ đọc, không chạy mã Python/shell tùy ý,
  không có công thức tính phí fix cứng — gồm đủ nhóm công cụ:
  (1) Tìm kiếm & quản lý chứng từ / phiên bản / phụ lục / email (document_tools)
  (2) Đọc & phân tích Excel / worksheet có cấu trúc 12 công cụ (excel_tools)
  (3) Đọc hiểu hợp đồng BHSK qua ocr_pro + hậu kỳ Stage-1 (bhsk_tools)
  (4) Nhận diện PII chuẩn DA2 (analyze_claim_pii)
  (5) Các công cụ cục bộ tương thích ngược (search_local_docs, inspect_doc_outline, read_local_doc)
- DEV_ONLY_SKILLS: chỉ bật tường minh khi thử nghiệm lập trình cục bộ (execute_python), KHÔNG bật production.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..bhsk.bhsk_tools import bhsk_analyze_contract, bhsk_inspect_contract, bhsk_read_section
from ..evidence import fold_vi, resolve_document_provenance
from ..tools import RISK_EXEC, RISK_READ, Tool, tool
from .document_tools import _guard_path, _page_map, build_document_tools
from .excel_tools import build_excel_tools

# Gắn phân loại cho bhsk_tools hiện có để ContextToolSelector định tuyến đúng
bhsk_inspect_contract.category = "bhsk"
bhsk_read_section.category = "bhsk"
bhsk_analyze_contract.category = "bhsk"


@tool(
    name="execute_python",
    description="[CHỈ DÙNG DEV/TEST CỤC BỘ — TẮT TRÊN PRODUCTION] Chạy đoạn mã Python cục bộ.",
    risk=RISK_EXEC,
    category="dev",
    parallel=False,
    timeout_s=30.0,
)
def execute_python(code: str) -> str:
    """Thực thi mã Python trong subprocess (chỉ dùng cho môi trường dev, bị chặn ở chế độ read_only)."""
    try:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=30,
        )
        output = proc.stdout
        if proc.stderr:
            output += f"\n[stderr]: {proc.stderr}"
        if proc.returncode != 0:
            output += f"\n[Exit code]: {proc.returncode}"
        return output.strip() if output.strip() else "(Code executed with no stdout output)"
    except subprocess.TimeoutExpired:
        return "[Error]: Execution timed out after 30 seconds."
    except Exception as e:
        return f"[Error]: Failed to execute python: {str(e)}"


@tool(
    name="search_local_docs",
    description="Tìm kiếm từ khóa không phân biệt dấu trong các tệp văn bản (.md, .txt, .json, .yaml, .csv, .py, .sh), kèm tên hợp đồng, phiên bản, trang PDF và dòng ngữ cảnh.",
    category="document",
    risk=RISK_READ,
    parallel=True,
)
def search_local_docs(
    query: str,
    root_dir: str = ".",
    max_results: int = 25,
    context_lines: int = 1,
) -> str:
    """Tìm kiếm trong tệp văn bản cục bộ (tương thích ngược, đã bổ sung bỏ dấu tiếng Việt & kiểm chứng nguồn)."""
    base = _guard_path(root_dir)
    results = []
    max_results = max(1, min(int(max_results), 50))
    context_lines = max(0, min(int(context_lines), 3))
    needle = fold_vi(query)
    if not needle:
        return "[Error]: query rỗng."
    skip_dirs = {".git", "models", "__pycache__", ".venv", ".cache", "node_modules"}

    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for file in sorted(files):
            if file.endswith((".md", ".txt", ".json", ".yaml", ".yml", ".py", ".sh", ".csv")):
                file_path = Path(root) / file
                try:
                    lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    prov = resolve_document_provenance(file_path, "\n".join(lines[:30]))
                    pmap = _page_map(lines)
                    for idx, line in enumerate(lines):
                        if needle in fold_vi(line):
                            rel_path = os.path.relpath(file_path, base)
                            lo = max(0, idx - context_lines)
                            hi = min(len(lines), idx + context_lines + 1)
                            snippet = " // ".join(
                                f"L{k + 1}: {lines[k].strip()[:220]}" for k in range(lo, hi) if lines[k].strip()
                            )
                            page_tag = f" | trang {pmap[idx + 1]}" if pmap[idx + 1] else ""
                            hd_tag = f" | HĐ {prov.contract_id} ({prov.contract_version})" if prov.contract_id else ""
                            results.append(f"{rel_path}:L{idx + 1}{page_tag}{hd_tag} | {snippet[:480]}")
                            if len(results) >= max_results:
                                break
                except Exception:
                    pass
            if len(results) >= max_results:
                break
        if len(results) >= max_results:
            break

    if not results:
        return f"Không tìm thấy kết quả nào chứa '{query}' trong {root_dir} (nếu là tệp Excel/PDF hãy dùng search_contract_documents hoặc search_sheet_cells)."
    return "\n".join(results)


@tool(
    name="inspect_doc_outline",
    description="Đọc mục lục đề mục (#/##/###), số trang PDF, số dòng, ước lượng token và vị trí các bảng của tệp văn bản/Markdown.",
    category="document",
    risk=RISK_READ,
    parallel=True,
)
def inspect_doc_outline(file_path: str) -> str:
    """Xem cấu trúc mục lục theo dòng & trang (tương thích ngược; với PDF/DOCX/Excel ưu tiên get_document_structure / describe_worksheet)."""
    target = _guard_path(file_path)
    text = target.read_text(encoding="utf-8", errors="replace")
    prov = resolve_document_provenance(target, text)
    lines = text.splitlines()
    pmap = _page_map(lines)
    headings = []
    table_starts = []
    in_table = False
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            ptag = f" [tr.{pmap[i]}]" if pmap[i] else ""
            headings.append(f"  L{i}{ptag}: {stripped[:160]}")
        is_tbl = stripped.startswith("|") and stripped.endswith("|")
        if is_tbl and not in_table:
            table_starts.append((i, pmap[i]))
            in_table = True
        elif not is_tbl and in_table:
            in_table = False
    est_tokens = max(1, len(text) // 3)
    parts = [
        f"File: {prov.file_name} | HĐ: {prov.contract_id or '(chưa rõ)'} | Phiên bản: {prov.contract_version} | SHA: {prov.source_hash}",
        f"Tổng số dòng: {len(lines)} | Độ dài: {len(text)} ký tự (~{est_tokens} tokens ước tính)",
    ]
    if headings:
        parts.append("Đề mục:\n" + "\n".join(headings[:120]))
    if table_starts:
        parts.append(
            "Vị trí bảng Markdown: "
            + ", ".join(f"L{n}" + (f" (tr.{p})" if p else "") for n, p in table_starts[:40])
        )
    if not headings and not table_starts:
        parts.append("Tài liệu văn bản thuần; hãy dùng read_local_doc hoặc read_document_range.")
    return "\n".join(parts)


@tool(
    name="read_local_doc",
    description="Đọc nội dung theo khoảng dòng (start_line đến end_line) của tệp văn bản/Markdown kèm số dòng, số trang PDF và nguồn kiểm chứng.",
    category="document",
    risk=RISK_READ,
    parallel=True,
)
def read_local_doc(file_path: str, start_line: int = 1, end_line: int = 150) -> str:
    """Đọc một đoạn dòng cụ thể từ file văn bản, kèm thông tin hợp đồng, phiên bản và trang."""
    target = _guard_path(file_path)
    start_line = max(1, int(start_line))
    end_line = max(start_line, int(end_line))
    if end_line - start_line + 1 > 250:
        end_line = start_line + 249
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    prov = resolve_document_provenance(target, "\n".join(lines[:40]))
    total = len(lines)
    if start_line > total:
        return f"[Info]: File chỉ có {total} dòng (yêu cầu start_line={start_line})."
    end_line = min(end_line, total)
    pmap = _page_map(lines)
    pages = sorted({pmap[i] for i in range(start_line, end_line + 1) if pmap[i] is not None})
    page_txt = f" | Trang PDF: {pages[0]}" + (f"–{pages[-1]}" if len(pages) > 1 else "") if pages else ""
    chunk = [f"L{idx}: {lines[idx - 1]}" for idx in range(start_line, end_line + 1)]
    text = "\n".join(chunk)
    if len(text) > 24000:
        text = text[:24000] + "\n... [Cắt bớt ở giới hạn 24.000 ký tự/lần đọc]"
    header = (
        f"=== {prov.file_name} (L{start_line}-L{end_line} / {total}){page_txt} ===\n"
        f"Nguồn kiểm chứng: HĐ {prov.contract_id or '(chưa rõ)'} · {prov.contract_version} · {prov.file_name}"
        + (f" · trang {pages[0]}" + (f"–{pages[-1]}" if len(pages) > 1 else "") if pages else f" · dòng {start_line}–{end_line}")
    )
    footer = f"\n[Còn tiếp từ dòng {end_line + 1}..{total}]" if end_line < total else "\n[Hết file]"
    return f"{header}\n{text}{footer}"


@tool(
    name="calculate_insurance_premium",
    description="[NGỪNG DÙNG TRÊN PRODUCTION] Phí SĐBS bắt buộc tính bằng engine KLAIM theo bộ công thức đã duyệt của chính hợp đồng.",
    risk=RISK_EXEC,
    category="dev",
    parallel=False,
)
def calculate_insurance_premium(risk_class: str, coverage_limit: float, insured_age: int) -> Dict[str, Any]:
    """Giữ export tương thích ngược cho test cũ; từ chối tự tính phí bằng hằng số cố định trên production."""
    return {
        "status": "DEPRECATED",
        "error": "Không được dùng tỷ lệ phí cố định để tính phí bảo hiểm. Mọi phép tính phí SĐBS phải thực hiện qua engine công thức đã duyệt của chính hợp đồng trong KLAIM.",
        "requested": {"risk_class": risk_class, "coverage_limit": coverage_limit, "insured_age": insured_age},
    }


@tool(
    name="analyze_claim_pii",
    description="Phân tích và phát hiện các trường thông tin định danh cá nhân (PII: CCCD/CMND, SĐT, Số GCNBH) theo chuẩn DA2 KLAIM.",
    category="analysis",
    risk=RISK_READ,
    parallel=True,
)
def analyze_claim_pii(text: str) -> Dict[str, Any]:
    """Nhận diện thông tin PII theo chuẩn DA2 KLAIM."""
    findings = []
    id_matches = re.findall(r"\b\d{9}\b|\b\d{12}\b", text)
    if id_matches:
        findings.append({"type": "CCCD/CMND", "count": len(id_matches), "action": "DELETE / MASK"})
    phone_matches = re.findall(r"\b(?:09|08|07|03|05)\d{8}\b", text)
    if phone_matches:
        findings.append({"type": "SoDienThoai", "count": len(phone_matches), "action": "DELETE / MASK"})
    cert_matches = re.findall(r"\b(?:GCN|HD|BCBT)[A-Z0-9_-]+\b", text, re.IGNORECASE)
    if cert_matches:
        findings.append({"type": "SoGCNBH", "count": len(cert_matches), "action": "REPLACE_PSEUDO"})
    return {
        "pii_detected": len(findings) > 0,
        "findings_count": len(findings),
        "details": findings,
        "recommendation": "Tuân thủ SOP DA2: Xóa tên, ngày sinh, CCCD; Thay thế Số GCNBH bằng mã giả nhất quán; không ghi giá trị PII ra log.",
    }


def create_workspace_skills(
    allowed_roots: Optional[Sequence[Path]] = None,
    *,
    include_bhsk: bool = True,
    include_legacy_text_tools: bool = False,
) -> List[Tool]:
    """Khởi tạo bộ công cụ an toàn chỉ-đọc gắn chặt phạm vi thư mục (sandbox) cho một phiên điều tra hồ sơ."""
    skills: List[Tool] = [
        *build_document_tools(allowed_roots),
        *build_excel_tools(allowed_roots),
        analyze_claim_pii,
    ]
    if include_bhsk:
        skills.extend([bhsk_inspect_contract, bhsk_read_section, bhsk_analyze_contract])
    if include_legacy_text_tools:
        skills.extend([search_local_docs, inspect_doc_outline, read_local_doc])
    return skills


PRODUCTION_SKILLS: List[Tool] = create_workspace_skills(None, include_bhsk=True, include_legacy_text_tools=False)
DEV_ONLY_SKILLS: List[Tool] = [execute_python]
# BUILTIN_SKILLS mặc định dùng hồ sơ an toàn production (không có execute_python / công thức fix cứng)
BUILTIN_SKILLS: List[Tool] = PRODUCTION_SKILLS
