"""
Phân tích tất cả file .md trong thư mục tài liệu BHSK bằng Qwen3.8-27B local.
Kết quả lưu vào analysis_results.json

Cách chạy:
    python docs/scripts/analyze_bhsk_docs.py
"""
import json
import re
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from openai import OpenAI

# ── Cấu hình ─────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:18020/v1"
API_KEY = "trolyao-qwen38-secret-key"
MODEL = "qwen3.8-27b"

DOCS_DIR = Path(r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK")
OUTPUT = DOCS_DIR / "analysis_results.json"

# Với MAX_LEN=100,000 tokens trên profile HyperQwen, 210K ký tự tiếng Việt (~70K tokens)
# xử lý an toàn trong 1 lượt; tài liệu lớn hơn được phân đoạn map-reduce thay vì cắt bỏ đuôi.
SINGLE_PASS_CHAR_LIMIT = 210_000
CHUNK_SIZE_CHARS = 150_000
CHUNK_OVERLAP_CHARS = 3_000

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """Bạn là chuyên viên phân tích nghiệp vụ bảo hiểm sức khỏe doanh nghiệp (BHSK).
Đọc kỹ toàn bộ tài liệu được cung cấp và trả về phân tích dưới dạng MỘT JSON object duy nhất.

Nguyên tắc độ chính xác:
1. CHỈ trích xuất thông tin có thật trong tài liệu; tuyệt đối không suy đoán hay tự thêm số liệu ngoài tài liệu.
2. Kiểm tra đầy đủ từng cột nhóm đối tượng, ghi chú phụ, ngoại lệ ("loại trừ", "trừ khi", "không áp dụng", "chỉ áp dụng"), thời gian chờ và hạn mức phụ (sub-limit).
3. Xuất dẫn chứng nguyên văn (evidence_quotes) và rule nghiệp vụ TRƯỚC khi viết summary và gaps_or_risks.

Output format (JSON hợp lệ, đúng thứ tự khóa, súc tích không dài dòng quá 25 phần tử mỗi mảng):
{
  "title": "tên tài liệu tiếng Việt",
  "doc_type": "contract | quotation | endorsement_rule | claim_report | premium_table | benefit_table | template | regulation | other",
  "evidence_quotes": ["3-5 đoạn trích nguyên văn quan trọng nhất (mỗi đoạn <= 250 ký tự) làm căn cứ cho các rule và kết luận"],
  "key_entities": ["tối đa 12 entity/khái niệm nghiệp vụ chính (vd: NĐBH, STBH, phí prorata...)"],
  "business_rules": ["tối đa 15 rule nghiệp vụ cốt lõi kèm điều kiện/ngoại lệ/con số chính xác"],
  "data_fields": ["tối đa 15 trường dữ liệu quan trọng nhất cần lưu DB"],
  "klaim_modules": ["DA0 | DA1 | DA2 | DA3 — module hệ thống KLAIM liên quan"],
  "summary": "tóm tắt 2-3 câu nội dung chính dựa trên dẫn chứng ở trên",
  "gaps_or_risks": ["tối đa 8 điểm thiếu, mâu thuẫn, điều kiện ngoại lệ dễ nhầm hoặc rủi ro cần lưu ý"]
}

Quy ước module:
- DA0: Platform (master data, IAM, cấu hình)
- DA1: SĐBS (endorsement tăng/giảm/chuyển nhóm)
- DA2: Ẩn danh hóa BCBT (anonymization)
- DA3: Chào phí (quotation, so sánh quyền lợi/điều khoản)"""


def _extract_json_dict(raw: str) -> dict:
    """Parse JSON safely from raw model output (strips markdown fences if present)."""
    cleaned = raw.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0]
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned.strip())


def _chunk_text(content: str, chunk_size: int = CHUNK_SIZE_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """Split huge documents at line boundaries with overlap instead of truncating tail sections."""
    chunks = []
    start = 0
    length = len(content)
    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            nl = content.rfind("\n", start + chunk_size // 2, end)
            if nl > start:
                end = nl + 1
        chunks.append(content[start:end])
        if end >= length:
            break
        start = max(start + 1, end - overlap)
    return chunks


def _call_analysis(client: OpenAI, system_prompt: str, user_prompt: str) -> tuple[dict, int]:
    """Call local Qwen3.8 with grounded reasoning + repetition-safe sampling."""
    total_tokens = 0
    for max_out in (8192, 12288):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.6,
            top_p=0.95,
            presence_penalty=0.6,
            max_tokens=max_out,
            response_format={"type": "json_object"},
            extra_body={
                "top_k": 20,
                "thinking_token_budget": 2048,
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "reasoning_effort": "medium",
                },
            },
        )
        choice = resp.choices[0]
        total_tokens += resp.usage.total_tokens if resp.usage else 0
        raw = choice.message.content or ""
        if choice.finish_reason == "length" and max_out < 12288:
            continue
        parsed = _extract_json_dict(raw)
        return parsed, total_tokens
    raise ValueError("Model exceeded output limit without producing valid JSON.")


def analyze_file(client: OpenAI, file_path: Path) -> dict:
    """Gọi API phân tích 1 file .md (tự động map-reduce nếu vượt SINGLE_PASS_CHAR_LIMIT)."""
    content = file_path.read_text(encoding="utf-8")

    # Bỏ qua file quá nhỏ
    if len(content) < 100:
        return {"_file": file_path.name, "_skip": "Quá ngắn (<100 chars)"}

    if len(content) <= SINGLE_PASS_CHAR_LIMIT:
        result, total_tokens = _call_analysis(
            client,
            SYSTEM_PROMPT,
            f"Phân tích tài liệu:\n\n{content}",
        )
        result["_file"] = str(file_path.relative_to(DOCS_DIR))
        result["_tokens"] = total_tokens
        return result

    # Map-reduce cho tài liệu cực lớn (> ~70K tokens) để không mất phần cuối
    chunks = _chunk_text(content)
    partials = []
    total_tokens = 0
    for idx, chunk in enumerate(chunks, 1):
        part, tok = _call_analysis(
            client,
            SYSTEM_PROMPT,
            f"Phân tích phần {idx}/{len(chunks)} của tài liệu '{file_path.name}':\n\n{chunk}",
        )
        partials.append(part)
        total_tokens += tok

    merged_prompt = (
        f"Tổng hợp {len(partials)} bản phân tích từng phần dưới đây của tài liệu '{file_path.name}' "
        "thành MỘT JSON phân tích thống nhất theo đúng schema (giữ nguyên các dẫn chứng và rule quan trọng, loại bỏ trùng lặp):\n\n"
        + json.dumps(partials, ensure_ascii=False, indent=2)
    )
    result, synth_tokens = _call_analysis(client, SYSTEM_PROMPT, merged_prompt)
    result["_file"] = str(file_path.relative_to(DOCS_DIR))
    result["_tokens"] = total_tokens + synth_tokens
    result["_chunks"] = len(chunks)
    return result


def main():
    client = OpenAI(base_url=API_BASE, api_key=API_KEY)

    # Kiểm tra kết nối
    try:
        models = client.models.list()
        print(f"✅ Kết nối OK — model: {models.data[0].id}")
    except Exception as e:
        print(f"❌ Không kết nối được API: {e}")
        print("   Đảm bảo container đang chạy: docker compose --profile single up -d")
        sys.exit(1)

    # Thu thập file .md
    md_files = sorted(DOCS_DIR.rglob("*.md"))
    print(f"📁 Tìm thấy {len(md_files)} file .md trong {DOCS_DIR.name}/\n")

    results = []
    success = 0
    errors = 0

    for i, f in enumerate(md_files, 1):
        rel = f.relative_to(DOCS_DIR)
        print(f"[{i}/{len(md_files)}] {rel}")

        try:
            result = analyze_file(client, f)
            if "_skip" in result:
                print(f"    ⏭️  {result['_skip']}")
            else:
                print(f"    ✅ {result.get('doc_type', '?')} — {result.get('_tokens', '?')} tokens")
                success += 1
            results.append(result)
        except json.JSONDecodeError as e:
            results.append({"_file": str(rel), "_error": f"JSON parse: {e}"})
            print(f"    ⚠️  JSON parse error")
            errors += 1
        except Exception as e:
            results.append({"_file": str(rel), "_error": str(e)})
            print(f"    ❌ {e}")
            errors += 1

        # Nhẹ nhàng với GPU
        time.sleep(1)

    # Lưu kết quả
    OUTPUT.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"\n{'='*60}")
    print(f"✅ Hoàn tất: {success} thành công, {errors} lỗi")
    print(f"📄 Kết quả: {OUTPUT}")


if __name__ == "__main__":
    main()
