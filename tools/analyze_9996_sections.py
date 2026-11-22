#!/usr/bin/env python3
"""
Phân tích chuyên sâu Quy tắc bảo hiểm 9996 (BHSK Doanh nghiệp Ưu Việt)
Sử dụng Qwen3.8-27B cục bộ trên RTX 3090 theo từng module nghiệp vụ KLAIM.
"""

import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.stdout.reconfigure(encoding='utf-8')

from agent.client import QwenClient, Message

DOC_PATH = r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK\Quy tac BH\9996\Quy tac 9996_OCR_ScreenAI.md"
OUTPUT_PATH = r"d:\projects\qwen38-27b-rtx3090\docs\PHAN_TICH_QUY_TAC_9996_QWEN38.md"

def main():
    print("=" * 75)
    print("📋 BẮT ĐẦU PHÂN TÍCH QUY TẮC BẢO HIỂM 9996 BẰNG QWEN3.8-27B (RTX 3090)")
    print(f"📄 Tệp nguồn: {DOC_PATH}")
    print("=" * 75)

    if not os.path.exists(DOC_PATH):
        print(f"❌ Không tìm thấy file: {DOC_PATH}")
        return

    with open(DOC_PATH, "r", encoding="utf-8", errors="ignore") as f:
        doc_text = f.read()

    client = QwenClient(
        base_url="http://localhost:18020/v1",
        api_key="trolyao-qwen38-secret-key",
        timeout=300
    )

    modules = [
        {
            "id": 1,
            "title": "THÔNG TIN PHÁP LÝ & CẤU TRÚC QUYỀN LỢI BẢO HIỂM (NỘI TRÚ / NGOẠI TRÚ / THAI SẢN / NHA KHOA)",
            "context": doc_text[:18000],
            "prompt": """Dựa trên văn bản Quy tắc 9996 (QĐ 9996/QĐ-BHBV ngày 25/09/2025 của Bảo hiểm Bảo Việt) được cung cấp, hãy phân tích chi tiết:
1. Thông tin pháp lý: Số quyết định, ngày ban hành, đối tượng bảo hiểm, độ tuổi tham gia/tái tục.
2. Cấu trúc quyền lợi:
   - Quyền lợi chính (Nội trú do ốm đau, phẫu thuật, phòng/giường bệnh, ICU, vận chuyển cấp cứu).
   - Quyền lợi bổ sung (Ngoại trú, thai sản, nha khoa, tử vong/thương tật vĩnh viễn).
Trình bày dưới dạng bảng so sánh và gạch đầu dòng rõ ràng, chuẩn phong cách thẩm định KLAIM."""
        },
        {
            "id": 2,
            "title": "CÁC ĐỊNH NGHĨA TRỌNG YẾU ẢNH HƯỞNG ĐẾN GIÁM ĐỊNH BỒI THƯỜNG",
            "context": doc_text[:20000],
            "prompt": """Dựa trên Chương 1 (Định nghĩa) của Quy tắc 9996, hãy phân tích các định nghĩa then chốt sau:
1. **Bệnh có sẵn (Pre-existing condition)**: Tiêu chí xác định, quy định mốc 36 tháng, căn cứ hồ sơ y tế.
2. **Bệnh đặc biệt (Special diseases)**: Danh mục các bệnh đặc biệt theo quy tắc (Ung thư, tim mạch, u bướu, viêm gan, đái tháo đường...).
3. **Bệnh nghề nghiệp & Dị tật bẩm sinh**.
4. **Chi phí y tế thực tế, hợp lý và cần thiết**: Điều kiện để chi phí được chấp thuận chi trả.
Nêu rõ tác động của từng định nghĩa tới quyết định bồi thường."""
        },
        {
            "id": 3,
            "title": "THỜI GIAN CHỜ (WAITING PERIOD) & CÁC ĐIỂM LOẠI TRỪ CHUNG",
            "context": doc_text[15000:35000],
            "prompt": """Dựa trên Quy tắc 9996, hãy tổng hợp và phân tích:
1. **Bảng Thời gian chờ**: Cho từng trường hợp: Tai nạn (0 ngày?), Bệnh thông thường (30 ngày?), Bệnh đặc biệt/có sẵn (365 ngày?), Thai sản (270/280/365 ngày?).
2. **Các điểm loại trừ chung (General Exclusions)**: Liệt kê các nhóm loại trừ chính (Hành vi cố ý, vi phạm pháp luật, thẩm mỹ, điều trị vô sinh, bệnh lây qua đường tình dục, chiến tranh...).
Trình bày có bảng biểu tóm tắt để cán bộ bồi thường dễ tra cứu."""
        },
        {
            "id": 4,
            "title": "KHUYẾN NGHỊ TỰ ĐỘNG HÓA RULE ENGINE & AI TRONG HỆ THỐNG KLAIM",
            "context": doc_text[:25000],
            "prompt": """Với tư cách là Kiến trúc sư giải pháp tự động hóa bồi thường KLAIM, hãy đưa ra khuyến nghị phân tầng xử lý:
1. **Nhóm Luật có thể Tự động hóa 100% (STP - Straight-Through Processing)** bằng C# Rule Engine (ví dụ: kiểm tra hiệu lực hợp đồng, thời gian chờ, hạn mức phụ/năm, công thức tính tỷ lệ).
2. **Nhóm Hồ sơ Bắt buộc Chuyển Chuyên viên (Human-in-the-loop / Manual Review)** (ví dụ: nghi vấn bệnh có sẵn, hóa đơn bất thường, phẫu thuật thẩm mỹ kết hợp điều trị bệnh).
3. **Ứng dụng AI (Qwen3.8-27B)**: Tự động trích xuất bảng kê viện phí, OCR bệnh án, tóm tắt lý do bồi thường."""
        }
    ]

    full_report = [
        "# BÁO CÁO PHÂN TÍCH NGHIỆP VỤ: QUY TẮC BẢO HIỂM 9996\n",
        "**Sản phẩm:** BẢO HIỆM SỨC KHỎE DOANH NGHIỆP ƯU VIỆT — TỔNG CÔNG TY BẢO HIỂM BẢO VIỆT\n",
        "**Văn bản áp dụng:** Quyết định số 9996/QĐ-BHBV ngày 25/09/2025\n",
        "**Phân tích bởi:** Mô hình AI Qwen3.8-27B (vLLM + DFlash2 trên NVIDIA RTX 3090)\n",
        "---\n\n"
    ]

    for m in modules:
        print(f"\n⏳ [Module {m['id']}/4]: Đang phân tích: {m['title']}...")
        sys_prompt = "Bạn là Chuyên gia Thẩm định & Giám định Bồi thường BHSK KLAIM. Hãy phân tích ngắn gọn, trực tiếp, đầy đủ thông tin bằng Markdown chuyên nghiệp."
        u_prompt = f"TÀI LIỆU QUY TẮC 9996:\n{m['context']}\n\nYÊU CẦU:\n{m['prompt']}"

        t0 = time.time()
        res = client.chat(
            messages=[
                Message(role="system", content=sys_prompt),
                Message(role="user", content=u_prompt)
            ],
            max_tokens=1500,
            temperature=0.2
        )
        elapsed = time.time() - t0
        content = res.content.strip()
        if not content and res.reasoning_content:
            content = res.reasoning_content.strip()

        print(f"✅ Hoàn thành ({elapsed:.1f}s, {res.usage.completion_tokens} tokens)")
        
        full_report.append(f"## {m['id']}. {m['title']}\n\n")
        full_report.append(content)
        full_report.append("\n\n---\n\n")

    final_document = "".join(full_report)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(final_document)

    print("\n" + "=" * 75)
    print("🏆 HOÀN THÀNH TOÀN BỘ PHÂN TÍCH QUY TẮC 9996!")
    print(f"💾 File báo cáo đã lưu tại: {OUTPUT_PATH}")
    print("=" * 75)

if __name__ == "__main__":
    main()
