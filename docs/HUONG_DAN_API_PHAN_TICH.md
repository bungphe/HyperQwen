# Hướng Dẫn Gọi API Qwen3.8-27B — Phân Tích Tài Liệu Hợp Đồng

## Thông Tin Kết Nối

| Tham số | Giá trị |
|---------|---------|
| **Endpoint** | `http://localhost:18020/v1` |
| **Model** | `qwen3.8-27b` |
| **API Key** | `trolyao-qwen38-secret-key` |
| **Max Context** | 32,768 tokens (~50 trang hợp đồng) |
| **API Standard** | OpenAI-compatible (vLLM) |

---

## 1. Cài Đặt

```bash
pip install openai
```

---

## 2. Ví Dụ Cơ Bản — Chat Completion

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:18020/v1",
    api_key="trolyao-qwen38-secret-key",
)

response = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[
        {"role": "system", "content": "Bạn là chuyên viên phân tích hợp đồng bảo hiểm sức khỏe doanh nghiệp tại Bảo Việt."},
        {"role": "user", "content": "Giải thích ngắn gọn 4 điều khoản tăng/giảm NĐBH trong bảo hiểm nhóm."}
    ],
    temperature=0.6,      # kết hợp thinking để phân tích sâu, không lặp
    top_p=0.95,
    presence_penalty=0.5,
    max_tokens=4096,
    extra_body={
        "top_k": 20,
        "thinking_token_budget": 2048,
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
    },
)

print(response.choices[0].message.content)
```

---

## 3. Đọc File .md Và Phân Tích

```python
from openai import OpenAI
from pathlib import Path

client = OpenAI(
    base_url="http://localhost:18020/v1",
    api_key="trolyao-qwen38-secret-key",
)

# Đọc tài liệu .md
doc_path = Path(r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK\QUY ĐỊNH VỀ ĐỐI TƯỢNG THAM GIA VÀ TĂNG GIẢM.md")
# Tìm file bằng glob nếu tên Unicode
if not doc_path.exists():
    parent = doc_path.parent
    doc_path = next(f for f in parent.iterdir() if "QUY" in f.name.upper() and f.suffix == ".md")

content = doc_path.read_text(encoding="utf-8")

response = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[
        {
            "role": "system",
            "content": (
                "Bạn là chuyên viên phân tích nghiệp vụ bảo hiểm sức khỏe doanh nghiệp. "
                "Nhiệm vụ: đọc tài liệu và trích xuất thông tin theo cấu trúc yêu cầu. "
                "Trả lời bằng tiếng Việt, format Markdown."
            )
        },
        {
            "role": "user",
            "content": f"""Phân tích tài liệu dưới đây và trích xuất:

1. **Điều kiện tham gia**: tuổi, sức khỏe, cư trú
2. **Nhóm đối tượng**: nhân viên, người thân, phân loại nhóm
3. **Quy định tăng/giảm giữa kỳ**: deadline khai báo, cách tính phí, hiệu lực
4. **Quy tắc đặc biệt**: phụ phí tuổi, ngưỡng STBH tự động, hoàn phí khi có claim
5. **Rủi ro/lưu ý**: các điểm có thể gây tranh chấp hoặc cần làm rõ

---
TÀI LIỆU:

{content}"""
        }
    ],
    temperature=0.6,
    top_p=0.95,
    presence_penalty=0.5,
    max_tokens=8192,
    extra_body={
        "top_k": 20,
        "thinking_token_budget": 3072,
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
    },
)

print(response.choices[0].message.content)
```

---

## 4. Streaming Response (Cho Tài Liệu Dài)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:18020/v1",
    api_key="trolyao-qwen38-secret-key",
)

stream = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[
        {"role": "system", "content": "Bạn là chuyên viên phân tích hợp đồng bảo hiểm."},
        {"role": "user", "content": "Phân tích chi tiết..."}  # nội dung dài
    ],
    temperature=0.6,
    top_p=0.95,
    presence_penalty=0.5,
    max_tokens=8192,
    extra_body={
        "top_k": 20,
        "thinking_token_budget": 3072,
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
    },
    stream=True,
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

---

## 5. Prompt Templates Cho KLAIM

### Template A — Phân Tích Hợp Đồng

```python
SYSTEM_ANALYZE_CONTRACT = """Bạn là chuyên viên phân tích hợp đồng bảo hiểm sức khỏe doanh nghiệp (BHSK) tại Bảo Việt.
Nhiệm vụ: đọc nội dung hợp đồng/bản chào và trích xuất thông tin cấu trúc.

Output format (Markdown):
## Thông tin chung
- Bên mua BH, CTBH, Môi giới
- Thời hạn BH, đơn vị tiền tệ

## Điều kiện tham gia
- Tuổi (min/max, trẻ sơ sinh, tái tục >65)
- Sức khỏe loại trừ
- Cư trú

## Bảng quyền lợi
| Nhóm | Quyền lợi | Giới hạn | Đồng chi trả |

## Điều khoản tăng/giảm
- Hạn khai báo, phương pháp tính phí, điều kiện hoàn phí

## Điều khoản đặc biệt
- Phụ phí tuổi, ngưỡng tự động, bệnh có sẵn

## Rủi ro & Lưu ý
- Điểm mâu thuẫn, thiếu rõ ràng, cần làm rõ với khách hàng"""

USER_ANALYZE_CONTRACT = """Phân tích hợp đồng/bản chào dưới đây theo format hệ thống:

---
{content}"""
```

### Template B — So Sánh Điều Khoản

```python
SYSTEM_COMPARE_CLAUSES = """Bạn là chuyên viên so sánh điều khoản bảo hiểm.
Nhiệm vụ: so sánh 2 bộ điều khoản và nêu rõ khác biệt.

Output format:
| Tiêu chí | Tài liệu A | Tài liệu B | Đánh giá |

Đánh giá: ✅ tương đương, ⚠️ khác biệt nhỏ, 🔴 khác biệt lớn"""

USER_COMPARE = """So sánh 2 bộ điều khoản:

--- TÀI LIỆU A ---
{doc_a}

--- TÀI LIỆU B ---
{doc_b}"""
```

### Template C — Trích Xuất Rule Nghiệp Vụ

```python
SYSTEM_EXTRACT_RULES = """Bạn là kỹ sư nghiệp vụ. Nhiệm vụ: đọc tài liệu và trích xuất business rules
dưới dạng JSON để import vào hệ thống rule engine.

Output format (JSON array):
[
  {
    "rule_code": "da1.endorsement.prorata_fee",
    "rule_type": "calculation",
    "description_vi": "Tính phí prorata tăng/giảm NĐBH",
    "parameters": {
      "method": "prorata",
      "basis": "daily"
    },
    "conditions": "Áp dụng cho ĐK#1, ĐK#2, ĐK#4",
    "source_reference": "Mục 5.1, trang 3"
  }
]"""

USER_EXTRACT_RULES = """Trích xuất tất cả business rules từ tài liệu:

---
{content}"""
```

---

## 6. Script Phân Tích Hàng Loạt

```python
"""
Phân tích tất cả file .md trong thư mục tài liệu BHSK.
Kết quả lưu vào analysis_results.json
"""
import json
import time
from pathlib import Path
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:18020/v1",
    api_key="trolyao-qwen38-secret-key",
)

DOCS_DIR = Path(r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK")
OUTPUT = DOCS_DIR / "analysis_results.json"

SYSTEM_PROMPT = """Bạn là chuyên viên phân tích nghiệp vụ BHSK. Đọc tài liệu và trả về JSON:
{
  "title": "tên tài liệu",
  "doc_type": "contract|quotation|endorsement_rule|claim_report|template|other",
  "summary": "tóm tắt 2-3 câu",
  "key_entities": ["danh sách entity nghiệp vụ chính"],
  "business_rules": ["danh sách rule nghiệp vụ phát hiện được"],
  "data_fields": ["danh sách trường dữ liệu quan trọng"],
  "klaim_modules": ["DA0|DA1|DA2|DA3 — module liên quan"],
  "gaps_or_risks": ["điểm thiếu hoặc rủi ro"]
}
Chỉ trả về JSON, không giải thích thêm."""

results = []

# Thu thập tất cả file .md (bao gồm thư mục con)
md_files = sorted(DOCS_DIR.rglob("*.md"))
print(f"Tìm thấy {len(md_files)} file .md")

for i, f in enumerate(md_files, 1):
    content = f.read_text(encoding="utf-8")
    
    # Bỏ qua file quá nhỏ
    if len(content) < 100:
        print(f"[{i}/{len(md_files)}] SKIP (quá ngắn): {f.relative_to(DOCS_DIR)}")
        continue
    
    # HyperQwen hỗ trợ 100K tokens (~280K-300K chars tiếng Việt); cắt cảnh báo ở 210K chars (~70K tokens)
    if len(content) > 210000:
        content = content[:210000] + "\n\n[... CẮT BỚT DO VƯỢT NGƯỠNG AN TOÀN 210K CHARS (nên chia chunk map-reduce) ...]"
    
    print(f"[{i}/{len(md_files)}] Đang phân tích: {f.relative_to(DOCS_DIR)}")
    
    try:
        resp = client.chat.completions.create(
            model="qwen3.8-27b",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Phân tích tài liệu:\n\n{content}"}
            ],
            temperature=0.6,
            top_p=0.95,
            presence_penalty=0.6,
            max_tokens=8192,
            response_format={"type": "json_object"},
            extra_body={
                "top_k": 20,
                "thinking_token_budget": 2048,
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
            },
        )
        
        raw = resp.choices[0].message.content
        # Tách JSON từ response (có thể có ```json wrapper)
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0]
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0]
        
        analysis = json.loads(raw.strip())
        analysis["_file"] = str(f.relative_to(DOCS_DIR))
        analysis["_tokens"] = resp.usage.total_tokens if resp.usage else None
        results.append(analysis)
        print(f"    ✅ OK ({resp.usage.total_tokens if resp.usage else '?'} tokens)")
        
    except json.JSONDecodeError as e:
        results.append({
            "_file": str(f.relative_to(DOCS_DIR)),
            "_error": f"JSON parse error: {e}",
            "_raw": raw[:500] if 'raw' in dir() else None
        })
        print(f"    ⚠️ JSON parse error")
    except Exception as e:
        results.append({
            "_file": str(f.relative_to(DOCS_DIR)),
            "_error": str(e)
        })
        print(f"    ❌ Error: {e}")
    
    # Nhẹ nhàng với GPU
    time.sleep(1)

# Lưu kết quả
OUTPUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n✅ Đã lưu {len(results)} kết quả vào {OUTPUT}")
```

---

## 7. Tích Hợp Với Hermes Mini Offline

Nếu muốn dùng qua [Hermes Mini Offline](file:///d:/projects/Hermes%20Mini%20Offline), cấu hình trong [models.yaml](file:///d:/projects/Hermes%20Mini%20Offline/configs/models.yaml):

```yaml
qwen38-local:
  provider: openai_compatible
  base_url: http://localhost:18020/v1
  api_key: trolyao-qwen38-secret-key
  model: qwen3.8-27b
  max_tokens: 4096
  temperature: 0.6
```

---

## 8. Lưu Ý Quan Trọng

> [!WARNING]
> **Context limit 100K tokens** (`MAX_LEN=100000`, KV cache 100,000 tokens). Nếu tài liệu vượt ~70K tokens (~210K ký tự tiếng Việt):
> - Chia chunks có overlap (map-reduce) và tổng hợp lại, như đã tích hợp trong `docs/scripts/analyze_bhsk_docs.py`
> - Hoặc dùng `agent/skills/builtins.py` (`inspect_doc_outline` + `read_local_doc`) để đọc theo mục lục & khoảng dòng

> [!TIP]
> **Chọn chế độ sampling đúng cho từng tác vụ:**
> - **Đọc hiểu & phân tích sâu (Thinking ON):** `temperature=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.5`, `max_tokens>=4096`, kèm `extra_body={"thinking_token_budget": 2048, "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"}}`. Với JSON phân tích, đặt **dẫn chứng nguyên văn trước — kết luận sau** và dùng `response_format={"type": "json_object"}` (hoặc `json_schema`, xem cảnh báo `enum` bên dưới).
> - **Trích xuất nhanh / kiểm định ngắn không thinking (Non-Thinking):** Qwen3.8 KHÔNG đọc `/no_think` trong prompt text! Phải tắt qua `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` kèm `temperature=0.0` và `presence_penalty=0.2` (tránh kết hợp `enable_thinking=True` với `temperature=0.0–0.2` gây lặp hoặc hết `max_tokens` khi đang `<think>`).

> [!IMPORTANT]
> **Luôn liệt kê tên trường & giá trị `enum` ngay trong prompt khi dùng `response_format: json_schema`:**
> - `xgrammar` / vLLM chỉ **ép mặt nạ token đầu ra**, **không** tự chèn danh sách `enum` vào prompt. Thiếu mô tả `enum` trong prompt khiến mô hình trích đúng dẫn chứng nhưng vẫn chọn sai nhãn `enum` (ví dụ kiểm chứng `ANA_01`: không ghi `enum` → `3/5` sai ở mọi mức từ `off` đến `budget=3072`; ghi rõ `enum` trong prompt → **`5/5`** ngay cả khi `enable_thinking=False`).
> - Đồng thời **không gửi `"enum": []`** (vLLM `0.32.0` / `xgrammar` trả HTTP 500), không đổi `enable_thinking` giữa chừng trên cùng phiên tài liệu dài (trượt Prefix Cache) và không gửi lại `reasoning_content` cũ vào `messages`.

### Tóm tắt kết quả đo A/B thực tế (19/12/2026, qua `qwen-gateway :18021`)

Đo `C=1` tuần tự, `3` lần lặp/ca (`72` lượt chính `off` / `low_b512` / `med_b1024` + `12` lượt follow-up `med_b2048` / `med_b3072`, `0` lỗi JSON, `0` `content` rỗng):

- **Không dùng `thinking_token_budget=512` (`effort=low`):** chạm trần **15/24 lượt (62,5%)**, tốn **+62%** token (`780 → 1.265`) nhưng không tăng tỷ lệ đạt (`12/24 → 12/24`) và tăng lật quyết định (`0 → 2` ca). Ngoài ra `effort=low` tốn thêm `+24` prompt tokens chỉ thị ngắn.
- **Giữ `enable_thinking=False` (`temp=0.0`) cho kiểm định/trích xuất cố định:** rẻ nhất (`1,00×` token), `0/8` ca lật. Với ca ngoại lệ nằm cột khác (`H02`), tăng thinking lên `2048`/`3072` vẫn dao động (`2/3` rồi `0/3`, tổng cộng `3/8 = 37,5%` đúng ở các lượt `medium` không chạm trần) → nên xử lý bằng lược đồ kiểm định tách trục thay vì ép thinking.
- **Chỉ bật `effort=medium` + `thinking_token_budget >= 2048` (`max_tokens >= 4096`) cho bài toán đa điều kiện / ranh giới:** sửa lỗi mốc biên `>= 50` ở `ANA_04` từ `0/3` (`off` & `512`) lên **`3/3`**, và tránh bị cắt ngang như `budget=1024` (`9/24 = 37,5%` chạm trần). Ở `budget=2048` và `3072`, `0/12` lượt chạm trần (mô hình tự dừng quanh `867–1.796` token).
- **Tránh bẫy nghĩ quá (`ANA_02`):** định nghĩa rõ từng giá trị `enum` nhạy cảm trong prompt để mô hình không tự diễn giải (ở `med_b1024`, `gap_type` lật từ `PERSONAL_DATA` đúng `3/3` sang `NO_GAP` `3/3`).

### Ví dụ bật / tắt thinking qua API:

```python
# Có thinking (phân tích sâu, giới hạn ngân sách think 2048 tokens)
extra_body={
    "thinking_token_budget": 2048,
    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
}

# Không thinking (trích xuất nhanh / kiểm tra đơn giản)
extra_body={"chat_template_kwargs": {"enable_thinking": False}}
```

---

## 9. Kiểm Tra Nhanh API

```python
# Test nhanh — chạy trực tiếp
from openai import OpenAI
client = OpenAI(base_url="http://localhost:18020/v1", api_key="trolyao-qwen38-secret-key")
r = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "Xin chào, model gì đang chạy?"}],
    temperature=0.0,
    max_tokens=100,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(r.choices[0].message.content)
print(f"Tokens: {r.usage.prompt_tokens} in / {r.usage.completion_tokens} out")
```
