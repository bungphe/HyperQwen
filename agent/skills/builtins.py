import os
import sys
import json
import subprocess
import re
from typing import Dict, Any, List
from ..tools import tool, Tool
from ..bhsk.bhsk_tools import bhsk_inspect_contract, bhsk_read_section, bhsk_analyze_contract

@tool(
    name="execute_python",
    description="Chạy một đoạn mã Python cục bộ để tính toán, xử lý dữ liệu hoặc thuật toán. Trả về stdout và kết quả."
)
def execute_python(code: str) -> str:
    """
    Thực thi mã Python trong subprocess với hỗ trợ UTF-8.
    """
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
            timeout=30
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
    description="Tìm kiếm từ khóa hoặc cụm từ trong các file tài liệu (.md, .txt, .json, .yaml, .py, .sh). Trả về đường dẫn, số dòng và ngữ cảnh xung quanh."
)
def search_local_docs(
    query: str,
    root_dir: str = ".",
    max_results: int = 25,
    context_lines: int = 1
) -> str:
    """
    Tìm kiếm văn bản trong tài liệu kèm ngữ cảnh dòng lân cận để tránh mất điều kiện phụ.
    """
    results = []
    max_results = max(1, min(int(max_results), 50))
    context_lines = max(0, min(int(context_lines), 3))
    pattern = re.compile(re.escape(query), re.IGNORECASE)
    skip_dirs = {".git", "models", "__pycache__", ".venv", ".cache", "node_modules"}

    for root, dirs, files in os.walk(root_dir):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for file in sorted(files):
            if file.endswith((".md", ".txt", ".json", ".yaml", ".yml", ".py", ".sh", ".csv")):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                        lines = f.read().splitlines()
                    for idx, line in enumerate(lines):
                        if pattern.search(line):
                            rel_path = os.path.relpath(file_path, root_dir)
                            lo = max(0, idx - context_lines)
                            hi = min(len(lines), idx + context_lines + 1)
                            snippet = " // ".join(
                                f"L{k+1}: {lines[k].strip()[:220]}"
                                for k in range(lo, hi)
                                if lines[k].strip()
                            )
                            results.append(f"{rel_path}:L{idx+1} | {snippet[:500]}")
                            if len(results) >= max_results:
                                break
                except Exception:
                    pass
            if len(results) >= max_results:
                break
        if len(results) >= max_results:
            break

    if not results:
        return f"Không tìm thấy kết quả nào chứa '{query}' trong {root_dir}"
    return "\n".join(results)


@tool(
    name="inspect_doc_outline",
    description="Đọc mục lục đề mục (#/##/###), số dòng, ước lượng số token và các khối bảng của một file tài liệu trước khi đọc chi tiết."
)
def inspect_doc_outline(file_path: str) -> str:
    """
    Trả về cấu trúc mục lục theo số dòng giúp điều hướng tài liệu dài chính xác.
    """
    if not os.path.isfile(file_path):
        return f"[Error]: Không tìm thấy file: {file_path}"
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        lines = text.splitlines()
        headings = []
        table_starts = []
        in_table = False
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                headings.append(f"  L{i}: {stripped[:160]}")
            is_tbl = stripped.startswith("|") and stripped.endswith("|")
            if is_tbl and not in_table:
                table_starts.append(i)
                in_table = True
            elif not is_tbl and in_table:
                in_table = False
        est_tokens = max(1, len(text) // 3)
        parts = [
            f"File: {file_path}",
            f"Tổng số dòng: {len(lines)} | Độ dài: {len(text)} ký tự (~{est_tokens} tokens ước tính)",
        ]
        if headings:
            parts.append("Đề mục:\n" + "\n".join(headings[:120]))
        if table_starts:
            parts.append("Vị trí các bảng Markdown (bắt đầu tại dòng): " + ", ".join(f"L{n}" for n in table_starts[:40]))
        if not headings and not table_starts:
            parts.append("Tài liệu văn bản thuần; hãy dùng read_local_doc với start_line=1, end_line=150.")
        return "\n".join(parts)
    except Exception as e:
        return f"[Error]: Không đọc được mục lục {file_path}: {str(e)}"


@tool(
    name="read_local_doc",
    description="Đọc chính xác nội dung theo khoảng dòng (start_line đến end_line) của một file tài liệu kèm số dòng để trích dẫn nguyên văn."
)
def read_local_doc(file_path: str, start_line: int = 1, end_line: int = 150) -> str:
    """
    Đọc một đoạn dòng cụ thể từ file văn bản, giữ nguyên nội dung từng dòng để đối chiếu và trích dẫn.
    """
    if not os.path.isfile(file_path):
        return f"[Error]: Không tìm thấy file: {file_path}"
    try:
        start_line = max(1, int(start_line))
        end_line = max(start_line, int(end_line))
        if end_line - start_line + 1 > 250:
            end_line = start_line + 249
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        total = len(lines)
        if start_line > total:
            return f"[Info]: File chỉ có {total} dòng (yêu cầu start_line={start_line})."
        end_line = min(end_line, total)
        chunk = [f"L{idx}: {lines[idx - 1]}" for idx in range(start_line, end_line + 1)]
        text = "\n".join(chunk)
        if len(text) > 32000:
            text = text[:32000] + "\n... [Cắt bớt ở giới hạn 32.000 ký tự/lần đọc]"
        header = f"=== {file_path} (L{start_line}-L{end_line} / {total}) ==="
        footer = f"\n[Còn tiếp từ dòng {end_line + 1}..{total}]" if end_line < total else "\n[Hết file]"
        return f"{header}\n{text}{footer}"
    except Exception as e:
        return f"[Error]: Không đọc được file {file_path}: {str(e)}"

@tool(
    name="calculate_insurance_premium",
    description="Tính phí bảo hiểm sức khỏe / tai nạn chính xác theo bảng tỷ lệ chuẩn nghiệp vụ."
)
def calculate_insurance_premium(risk_class: str, coverage_limit: float, insured_age: int) -> Dict[str, Any]:
    """
    Tính phí bảo hiểm theo công thức nghiệp vụ (Deterministic Rule Engine).
    """
    risk_rates = {
        "A": 0.0015,  # Hành chính, văn phòng
        "B": 0.0025,  # Lao động nhẹ, di chuyển nhiều
        "C": 0.0040,  # Lao động nặng, công trường
        "D": 0.0070   # Nguy hiểm cao
    }

    base_rate = risk_rates.get(risk_class.upper(), 0.0025)
    
    # Hệ số tuổi
    if insured_age < 18:
        age_factor = 1.10
    elif 18 <= insured_age <= 45:
        age_factor = 1.00
    elif 46 <= insured_age <= 55:
        age_factor = 1.25
    elif 56 <= insured_age <= 65:
        age_factor = 1.60
    else:
        age_factor = 2.20

    premium = coverage_limit * base_rate * age_factor
    vat = premium * 0.10
    total_premium = round(premium + vat)

    return {
        "risk_class": risk_class.upper(),
        "coverage_limit": coverage_limit,
        "insured_age": insured_age,
        "base_rate": base_rate,
        "age_factor": age_factor,
        "net_premium": round(premium),
        "vat_10pct": round(vat),
        "total_premium_vnd": total_premium
    }

@tool(
    name="analyze_claim_pii",
    description="Phân tích và phát hiện các trường thông tin định danh cá nhân (PII) trong dữ liệu hồ sơ bồi thường."
)
def analyze_claim_pii(text: str) -> Dict[str, Any]:
    """
    Nhận diện thông tin PII theo chuẩn DA2 KLAIM.
    """
    findings = []
    
    # CCCD / CMND (9 hoặc 12 chữ số)
    id_matches = re.findall(r"\b\d{9}\b|\b\d{12}\b", text)
    if id_matches:
        findings.append({"type": "CCCD/CMND", "values": id_matches, "action": "DELETE / MASK"})

    # Số điện thoại VN
    phone_matches = re.findall(r"\b(?:09|08|07|03|05)\d{8}\b", text)
    if phone_matches:
        findings.append({"type": "SoDienThoai", "values": phone_matches, "action": "DELETE / MASK"})

    # Số GCNBH / Hợp đồng
    cert_matches = re.findall(r"\b(?:GCN|HD|BCBT)[A-Z0-9_-]+\b", text, re.IGNORECASE)
    if cert_matches:
        findings.append({"type": "SoGCNBH", "values": cert_matches, "action": "REPLACE_PSEUDO"})

    return {
        "pii_detected": len(findings) > 0,
        "findings_count": len(findings),
        "details": findings,
        "recommendation": "Tuân thủ SOP DA2: Xóa tên, ngày sinh, CCCD; Thay thế Số GCNBH bằng mã giả nhất quán."
    }

BUILTIN_SKILLS: List[Tool] = [
    execute_python,
    search_local_docs,
    inspect_doc_outline,
    read_local_doc,
    calculate_insurance_premium,
    analyze_claim_pii,
    bhsk_inspect_contract,
    bhsk_read_section,
    bhsk_analyze_contract,
]
