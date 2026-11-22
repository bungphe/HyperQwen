#!/usr/bin/env python3
"""
Sử dụng Qwen3.8-27B (vLLM + DFlash2 trên RTX 3090) để đọc và phân tích toàn diện
tất cả các tài liệu mẫu hợp đồng BHSK trong thư mục Tai lieu du an BHSK.
"""

import sys
import os
import glob
import json
import urllib.request
import time

sys.stdout.reconfigure(encoding='utf-8')

BASE_DOC_DIR = r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK"
OUTPUT_REPORT = r"d:\projects\klaim-agent-integration\docs\analysis\QWEN38_PHAN_TICH_HOP_DONG_BHSK.md"
API_URL = "http://localhost:18020/v1/chat/completions"
API_KEY = "trolyao-qwen38-secret-key"


def call_qwen(prompt: str, system_prompt: str = "", max_tokens: int = 4096, temp: float = 0.2) -> str:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": "qwen3.8-27b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp
    }

    req = urllib.request.Request(API_URL, data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            choice = res_data["choices"][0]
            msg = choice.get("message", {})
            content = msg.get("content", "")
            reasoning = msg.get("reasoning_content", "")
            return content, reasoning
    except Exception as e:
        print(f"❌ Lỗi gọi Qwen3.8 API: {e}")
        return f"Lỗi: {e}", ""


def read_file_safe(path: str, max_chars: int = 20000) -> str:
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
            if len(content) > max_chars:
                return content[:max_chars] + f"\n\n...[Đã cắt bớt {len(content)-max_chars} ký tự]..."
            return content
    except Exception as e:
        return f"[Lỗi đọc file: {e}]"


def main():
    print("=" * 80)
    print("🚀 BẮT ĐẦU PHÂN TÍCH TÀI LIỆU HỢP ĐỒNG BHSK VỚI QWEN3.8-27B (RTX 3090)")
    print(f"📁 Thư mục nguồn: {BASE_DOC_DIR}")
    print(f"📄 File báo cáo đích: {OUTPUT_REPORT}")
    print("=" * 80)

    # 1. Tìm các file hợp đồng chính
    contract_files = {}

    # Mẫu ITC
    itc_files = glob.glob(os.path.join(BASE_DOC_DIR, "Mau hop dong ITC", "*.md"))
    for f in itc_files:
        contract_files[f"ITC - {os.path.basename(f)}"] = f

    # Mẫu BO
    bo_files = glob.glob(os.path.join(BASE_DOC_DIR, "Mau hop dong BO", "*.md"))
    for f in bo_files:
        contract_files[f"BO - {os.path.basename(f)}"] = f

    # Mẫu Doanh nghiệp từ các cán bộ (Tùng, Thắng, Minh)
    tung_6028 = glob.glob(os.path.join(BASE_DOC_DIR, "Bo mau hop dong_Tung gui", "6028", "*.md"))
    for f in tung_6028:
        contract_files[f"Tung_6028 - {os.path.basename(f)}"] = f

    tung_9996 = glob.glob(os.path.join(BASE_DOC_DIR, "Bo mau hop dong_Tung gui", "9996", "*.md"))
    for f in tung_9996:
        contract_files[f"Tung_9996 - {os.path.basename(f)}"] = f

    thang_files = glob.glob(os.path.join(BASE_DOC_DIR, "Bo mau hop dong_Thang gui", "*.md"))
    for f in thang_files:
        contract_files[f"Thang - {os.path.basename(f)}"] = f

    minh_files = glob.glob(os.path.join(BASE_DOC_DIR, "Bo mau hop dong_Minh gui", "*.md"))
    for f in minh_files:
        contract_files[f"Minh - {os.path.basename(f)}"] = f

    # Bản chào thị trường
    market_files = glob.glob(os.path.join(BASE_DOC_DIR, "Bản chào từ thị trường", "*.md"))
    for f in market_files:
        contract_files[f"ThiTruong - {os.path.basename(f)}"] = f

    # Quy định tăng giảm
    tang_giam_file = os.path.join(BASE_DOC_DIR, "QUY ĐỊNH VỀ ĐỐI TƯOERC THAM GIA VÀ TĂNG GIẢM.md")
    if not os.path.exists(tang_giam_file):
        for candidate in glob.glob(os.path.join(BASE_DOC_DIR, "*TA*NG GIA*M*.md")):
            tang_giam_file = candidate
            break
    if os.path.exists(tang_giam_file):
        contract_files["QuyDinh_TangGiam"] = tang_giam_file

    print(f"📑 Tìm thấy {len(contract_files)} tài liệu markdown hợp đồng cần phân tích.")

    # 2. Đọc tóm tắt và gom nhóm tài liệu theo từng dòng sản phẩm
    sections_data = {
        "ITC": [],
        "BO": [],
        "DoanhNghiep_6028_9996": [],
        "ThiTruong": [],
        "QuyDinh_NghiepVu": []
    }

    for key, path in contract_files.items():
        content = read_file_safe(path, max_chars=12000)
        if not content:
            continue
        if "ITC" in key:
            sections_data["ITC"].append((key, content))
        elif "BO" in key:
            sections_data["BO"].append((key, content))
        elif "ThiTruong" in key:
            sections_data["ThiTruong"].append((key, content))
        elif "TangGiam" in key or "QUY" in key:
            sections_data["QuyDinh_NghiepVu"].append((key, content))
        else:
            sections_data["DoanhNghiep_6028_9996"].append((key, content))

    report_sections = []
    report_sections.append("# Báo cáo Phân tích Chuyên sâu Toàn diện Tài liệu Hợp đồng Bảo hiểm Sức khỏe (BHSK)")
    report_sections.append(f"\n*Được thực hiện tự động bởi mô hình **Qwen3.8-27B (NVIDIA RTX 3090, vLLM + DFlash2, context 24K tokens)***\n*Ngày phân tích: {time.strftime('%d/%m/%Y %H:%M:%S')}*\n")

    sys_prompt = "Bạn là Chuyên gia Cao cấp về Thẩm định Bảo hiểm Sức khỏe (Senior Health Underwriting Specialist) và Kiến trúc sư Hệ thống Bảo hiểm. Hãy đọc kỹ tài liệu được cung cấp và đưa ra phân tích chuyên sâu, sắc bén, chính xác về cấu trúc điều khoản, quyền lợi, điểm loại trừ, quy tắc nghiệp vụ và các điểm lưu ý kỹ thuật/rule engine."

    # Phân tích từng nhóm
    groups_to_analyze = [
        ("Phần 1: Phân tích Dòng Hợp đồng Doanh nghiệp (Quy tắc 6028 & 9996)", "DoanhNghiep_6028_9996", """Hãy phân tích chuyên sâu các mẫu hợp đồng doanh nghiệp (mẫu 6028 và 9996, hợp đồng nhân viên) theo các khía cạnh:
1. Cấu trúc hợp đồng chuẩn (Các điều khoản chính, phụ lục đính kèm, định dạng bảng quyền lợi).
2. Đối tượng bảo hiểm, độ tuổi tham gia, phân loại nhân sự & người phụ thuộc.
3. Cơ cấu quyền lợi chính (Nội trú) và bổ sung (Ngoại trú, Thai sản, Nha khoa, Tai nạn).
4. Mức khấu trừ (Deductible), Tỷ lệ đồng chi trả (Co-pay), và Giới hạn phụ (Sub-limits).
5. Các điều khoản đặc thù về tăng/giảm nhân viên, hoàn phí và thời gian thông báo."""),

        ("Phần 2: Phân tích Dòng Hợp đồng Bảo Việt Intercare (ITC)", "ITC", """Hãy phân tích chuyên sâu các mẫu hợp đồng và bản chào Bảo Việt Intercare (ITC) (cho khách hàng tổ chức và cá nhân):
1. Đặc thù của hợp đồng ITC (phạm vi vùng bảo hiểm, chuẩn quốc tế, cấu trúc song ngữ).
2. Phân hạng chương trình (Select, Essential, Classic, Gold, Diamond...) và hạn mức tối đa/năm.
3. Các quyền lợi cao cấp (Vận chuyển cấp cứu quốc tế, điều trị ung thư, cấy ghép nội tạng).
4. Thời gian chờ đối với bệnh có sẵn, bệnh đặc biệt, thai sản trong ITC.
5. Quy định bảo lãnh viện phí và quy trình thanh toán quốc tế."""),

        ("Phần 3: Phân tích Dòng Hợp đồng Benefits One (SME Facility)", "BO", """Hãy phân tích chuyên sâu mẫu hợp đồng Benefits One (SME Facility):
1. Định vị sản phẩm Benefits One (gói giải pháp phúc lợi doanh nghiệp vừa và nhỏ).
2. Thiết kế quyền lợi và bảng phí đóng theo nhóm nhân viên (Tier/Class).
3. Cơ chế kích hoạt bảo hiểm, điều kiện tối thiểu về số lượng nhân sự tham gia.
4. Sự khác biệt giữa Benefits One với hợp đồng chuẩn 6028/9996."""),

        ("Phần 4: Phân tích Mẫu Bản chào & Hợp đồng Thị trường So sánh", "ThiTruong", """Hãy phân tích các mẫu hợp đồng và bản chào từ thị trường (Bản chào số 1, số 3, số 4):
1. So sánh sự khác biệt về cấu trúc điều khoản so với chuẩn Bảo Việt.
2. Các điểm sáng tạo hoặc rủi ro trong cách diễn đạt điều khoản của thị trường (ví dụ: định nghĩa bệnh có sẵn, thời gian nộp hồ sơ bồi thường, điều khoản chia sẻ chi phí).
3. Đánh giá tính cạnh tranh và các điểm cần lưu ý khi đối soát chào phí trong DA3."""),

        ("Phần 5: Quy tắc Biến động Đối tượng Tham gia & Tăng/Giảm Nhân sự (DA1 SĐBS)", "QuyDinh_NghiepVu", """Hãy phân tích các quy định về đối tượng tham gia và tăng/giảm nhân sự:
1. Quy tắc thêm mới nhân viên (Thời hạn thông báo, ngày hiệu lực, tính phí theo tỷ lệ thời gian prorata).
2. Quy tắc giảm/nghỉ việc nhân viên (Điều kiện hoàn phí, điều kiện chưa có bồi thường).
3. Quy tắc thay thế nhân viên hoặc chuyển hạng chương trình bảo hiểm.
4. Các công thức toán học và điều kiện biên (Boundary conditions) cần đưa vào Rule Engine của KLAIM DA1.""")
    ]

    for title, group_key, question in groups_to_analyze:
        print(f"\n🧠 Đang phân tích: {title}...")
        docs_list = sections_data.get(group_key, [])
        if not docs_list:
            print(f"⚠️ Không có tài liệu cho nhóm {group_key}, bỏ qua.")
            continue

        doc_context = ""
        for name, text in docs_list[:4]: # Giới hạn tối đa 4 file tiêu biểu cho mỗi nhóm
            doc_context += f"\n--- TÀI LIỆU: {name} ---\n{text}\n"

        prompt = f"""{question}

DƯỚI ĐÂY LÀ NỘI DUNG TRÍCH XUẤT TỪ CÁC TÀI LIỆU GỐC LIÊN QUAN:
{doc_context}

Hãy trình bày phân tích chi tiết, đầy đủ bảng biểu, số liệu và lập luận nghiệp vụ chuyên sâu bằng Markdown."""

        content, reasoning = call_qwen(prompt, system_prompt=sys_prompt, max_tokens=4096)
        print(f"✅ Hoàn thành phân tích {title} ({len(content)} ký tự)")

        report_sections.append(f"\n## {title}\n")
        report_sections.append(content)

    # Tổng kết & Ma trận đối chiếu tổng thể
    print("\n🧠 Đang tổng hợp Ma trận So sánh và Khuyến nghị Hệ thống KLAIM...")
    summary_prompt = """Dựa trên toàn bộ phân tích về các dòng hợp đồng BHSK (6028, 9996, ITC, Benefits One, Bản chào thị trường), hãy xây dựng:
1. **Bảng Ma trận So sánh Tổng hợp** giữa các dòng hợp đồng (Đối tượng, Hạn mức, Phạm vi địa lý, Đồng chi trả, Thời gian chờ, Quy tắc hoàn phí).
2. **Khuyến nghị kiến trúc cho Rule Engine KLAIM (DA1, DA2, DA3)**:
   - Các trường dữ liệu cốt lõi bắt buộc phải chuẩn hóa trong Data Schema.
   - Các quy tắc nghiệp vụ tự động hóa (SĐBS, tính phí bổ sung, kiểm tra điều kiện bồi thường).
   - Các điểm ngoại lệ (Exceptions) cần phê duyệt nghiệp vụ có giám sát."""

    summary_content, _ = call_qwen(summary_prompt, system_prompt=sys_prompt, max_tokens=3000)
    report_sections.append("\n## Phần 6: Ma trận So sánh Tổng thể & Đề xuất cho Hệ thống KLAIM\n")
    report_sections.append(summary_content)

    # Ghi file báo cáo
    os.makedirs(os.path.dirname(OUTPUT_REPORT), exist_ok=True)
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(report_sections))

    print(f"\n🎉 ĐÃ XUẤT BÁO CÁO THÀNH CÔNG TẠI: {OUTPUT_REPORT}")
    print(f"📊 Kích thước file báo cáo: {os.path.getsize(OUTPUT_REPORT):,} bytes")


if __name__ == "__main__":
    main()
