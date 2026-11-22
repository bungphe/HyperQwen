#!/usr/bin/env python3
"""
Sử dụng Qwen3.8-27B (RTX 3090) để phân tích toàn diện Quy tắc bảo hiểm 9996
(Quy tắc BHSK Doanh Nghiệp Ưu Việt - Bảo hiểm Bảo Việt)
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

    print(f"📊 Dung lượng tài liệu: {len(doc_text):,} ký tự (~{len(doc_text.split()):,} từ)")

    client = QwenClient(
        base_url="http://localhost:18020/v1",
        api_key="trolyao-qwen38-secret-key",
        timeout=600
    )

    system_prompt = (
        "Bạn là Chuyên gia Cao cấp về Thẩm định & Giám định Bồi thường Bảo hiểm Sức khỏe (Senior Health Underwriter & Claim Specialist) của hệ thống KLAIM. "
        "Hãy phân tích chi tiết, bám sát các điều khoản pháp lý và quy tắc nghiệp vụ trong tài liệu được cung cấp. Trả lời bằng Markdown chuyên nghiệp, có bảng biểu so sánh."
    )

    # Chọn lọc các phần quy tắc cốt lõi (30,000 ký tự đầu tiên chứa đầy đủ Chương 1, 2, 3, 4, 5)
    user_prompt = f"""Dưới đây là văn bản Quy tắc Bảo hiểm Sức khỏe Doanh nghiệp Ưu Việt (Ban hành theo Quyết định số 9996/QĐ-BHBV ngày 25/09/2025 của Tổng Giám đốc Tổng Công ty Bảo hiểm Bảo Việt):

=== VĂN BẢN QUY TẮC 9996 ===
{doc_text[:32000]}
=== HẾT VĂN BẢN ===

Hãy phân tích toàn diện và lập báo cáo thẩm định chi tiết theo các mục sau:

# 1. THÔNG TIN PHÁP LÝ & ĐỐI TƯỢNG BẢO HIỂM
- Tên sản phẩm, số quyết định ban hành, ngày ban hành.
- Độ tuổi tham gia bảo hiểm, độ tuổi tái tục, điều kiện tham gia (hợp đồng nhóm doanh nghiệp).

# 2. CẤU TRÚC PHẠM VI & QUYỀN LỢI BẢO HIỂM
- Quyền lợi bảo hiểm chính (Điều trị nội trú do ốm đau/tai nạn, phẫu thuật, nằm viện, hồi sức tích cực ICU).
- Quyền lợi bảo hiểm bổ sung (Ngoại trú, nha khoa, thai sản, tử vong & thương tật vĩnh viễn do tai nạn/ốm đau).

# 3. CÁC ĐỊNH NGHĨA TRỌNG YẾU ẢNH HƯỞNG ĐẾN THẨM ĐỊNH & BỒI THƯỜNG
- **Bệnh có sẵn (Pre-existing Condition)**: Định nghĩa, mốc thời gian 36 tháng, căn cứ xác định.
- **Bệnh đặc biệt (Special Disease)**: Danh mục các bệnh đặc biệt theo quy tắc.
- **Bệnh nghề nghiệp & Dị tật bẩm sinh**.
- **Chi phí y tế thực tế, hợp lý và cần thiết**.

# 4. THỜI GIAN CHỜ (WAITING PERIOD) & ĐỒNG CHI TRẢ (CO-PAY)
- Lập bảng thời gian chờ cho từng trường hợp: Tai nạn, ốm đau thông thường, bệnh đặc biệt, bệnh có sẵn, thai sản, nha khoa.
- Quy định đồng chi trả đối với trẻ em hoặc bệnh viện tư nhân/quốc tế (nếu có).

# 5. CÁC ĐIỂM LOẠI TRỪ CHUNG (EXCLUSIONS)
- Tổng hợp các trường hợp loại trừ bồi thường quan trọng nhất.

# 6. KHUYẾN NGHỊ KIẾN TRÚC RULE ENGINE CHO HỆ THỐNG KLAIM
- **Luật tự động hóa 100% (Automated Rules)**: Những quy tắc nào có thể tự động duyệt/từ chối bằng C# Rule Engine mà không cần con người?
- **Luật chuyển chuyên viên xử lý (Human-in-the-loop / Manual Review)**: Những trường hợp mơ hồ nào cần cán bộ bồi thường can thiệp?
"""

    print("⏳ Đang gửi request và phân tích tài liệu với Qwen3.8-27B (RTX 3090)...", flush=True)
    t0 = time.time()
    
    response = client.chat(
        messages=[
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_prompt)
        ],
        max_tokens=3000,
        temperature=0.2
    )

    t_total = time.time() - t0
    report_content = response.content

    print("\n" + "=" * 75)
    print("🎯 BÁO CÁO PHÂN TÍCH TÀI LIỆU QUY TẮC 9996 HOÀN TẤT:")
    print("=" * 75)
    print(report_content)
    print("=" * 75)
    print(f"\n📊 Thống kê: {response.usage.completion_tokens} tokens | ⏱️ {t_total:.2f}s ({response.throughput:.1f} tok/s)")

    # Lưu báo cáo vào file markdown
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"💾 Đã lưu thành công báo cáo vào: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
