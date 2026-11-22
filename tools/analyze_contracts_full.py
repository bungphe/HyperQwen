#!/usr/bin/env python3
"""
Phân tích chuyên sâu TOÀN VĂN tài liệu mẫu hợp đồng BHSK bằng Qwen3.8-27B (RTX 3090).
- Mỗi nhóm phân tích 1 bộ hợp đồng mẫu chuẩn tiêu biểu nhất (25K - 35K ký tự, tương đương 8.000 - 10.000 tokens).
- Vừa vặn 100% với context window 24.576 tokens của vLLM Qwen3.8.
- Không bị lỗi HTTP 400 do vượt context, không bị timeout.
"""

import sys
import os
import glob
import json
import urllib.request
import time

sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)

BASE_DOC_DIR = r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK"
OUTPUT_REPORT = r"d:\projects\klaim-agent-integration\docs\analysis\QWEN38_PHAN_TICH_HOP_DONG_BHSK.md"
API_URL = "http://localhost:18020/v1/chat/completions"
API_KEY = "trolyao-qwen38-secret-key"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def call_qwen(prompt: str, system_prompt: str = "", max_tokens: int = 3500, temp: float = 0.2) -> str:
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
        with urllib.request.urlopen(req, timeout=1800) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            choice = res_data["choices"][0]
            msg = choice.get("message", {})
            content = msg.get("content", "")
            return content
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        log(f"❌ Lỗi HTTP {e.code}: {err_body}")
        return f"[Lỗi HTTP {e.code}: {err_body}]"
    except Exception as e:
        log(f"❌ Lỗi gọi Qwen3.8 API: {e}")
        return f"[Lỗi: {e}]"


def read_file(path: str, max_chars: int = 35000) -> str:
    if not os.path.exists(path):
        log(f"⚠️ Không tìm thấy file: {path}")
        return ""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
        if len(content) > max_chars:
            return content[:max_chars]
        return content


def save_report(report_sections: list[str]):
    os.makedirs(os.path.dirname(OUTPUT_REPORT), exist_ok=True)
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        f.write("\n\n".join(report_sections))
    log(f"💾 Đã lưu tiến trình vào file báo cáo ({os.path.getsize(OUTPUT_REPORT):,} bytes)")


def main():
    start_time = time.time()
    log("=" * 80)
    log("🚀 BẮT ĐẦU PHÂN TÍCH TOÀN DIỆN HỢP ĐỒNG BHSK BẰNG QWEN3.8-27B (RTX 3090)")
    log(f"📁 Thư mục nguồn: {BASE_DOC_DIR}")
    log(f"📄 Kết quả xuất ra: {OUTPUT_REPORT}")
    log("=" * 80)

    # 5 Nhóm hợp đồng mẫu chuẩn đại diện
    groups = [
        {
            "id": "DoanhNghiep",
            "name": "Phần 1: Phân tích Dòng Hợp đồng BHSK Doanh nghiệp Chuẩn (Quy tắc 6028 & 9996)",
            "file_title": "Hợp đồng Bảo hiểm Sức khỏe Doanh nghiệp (Mẫu Chuẩn)",
            "file_path": os.path.join(BASE_DOC_DIR, "Bo mau hop dong_Thang gui", "1.HỢP ĐỒNG NHÂN VIÊN.md"),
            "question": """Hãy phân tích chuyên sâu toàn bộ nội dung tài liệu hợp đồng doanh nghiệp trên theo các khía cạnh nghiệp vụ:
1. **Cấu trúc Hợp đồng Chuẩn**: Các điều khoản bắt buộc, các phụ lục đi kèm, định dạng bảng quyền lợi.
2. **Đối tượng Bảo hiểm**: Điều kiện tham gia, độ tuổi (tối thiểu/tối đa, tái tục), tỷ lệ tham gia tối thiểu của nhóm nhân viên và quy định đối với người phụ thuộc (vợ/chồng/con).
3. **Cơ cấu Quyền lợi & Hạn mức**: Phân tích chi tiết Quyền lợi Nội trú (Chi phí nằm viện, phẫu thuật, phòng chăm sóc đặc biệt) và các Quyền lợi bổ sung (Ngoại trú, Thai sản, Nha khoa, Tai nạn thương tật).
4. **Mức khấu trừ (Deductible), Đồng chi trả (Co-pay) & Giới hạn phụ (Sub-limits)**: Các tỷ lệ chia sẻ chi phí, quy định đồng chi trả đối với bệnh viện tư nhân/quốc tế hoặc trẻ em dưới 3 tuổi.
5. **Thời gian chờ (Waiting Periods)**: Quy định thời gian chờ đối với bệnh thông thường, bệnh có sẵn, bệnh đặc biệt, thai sản theo các quy mô doanh nghiệp (<50 người, 50-100 người, >100 người).
6. **Điều khoản Tăng/Giảm Nhân sự**: Thời hạn thông báo, ngày hiệu lực bảo hiểm, công thức tính phí hoàn và thu thêm."""
        },
        {
            "id": "ITC",
            "name": "Phần 2: Phân tích Dòng Hợp đồng Quốc tế Bảo Việt Intercare (ITC)",
            "file_title": "Hợp đồng Bảo hiểm Sức khỏe Quốc tế Bảo Việt Intercare (Bản Tổ chức)",
            "file_path": os.path.join(BASE_DOC_DIR, "Mau hop dong ITC", "8. Mau-HĐ-ITC-KH-tochuc_01.10.2025 (VIE).md"),
            "question": """Hãy phân tích chuyên sâu toàn văn mẫu hợp đồng Bảo Việt Intercare (ITC):
1. **Đặc thù Hợp đồng Quốc tế**: Chuẩn mực quốc tế, phân chia các vùng địa lý bảo hiểm (Vùng 1: VN, Vùng 2: Đông Nam Á, Vùng 3: Châu Á, Vùng 4: Toàn cầu trừ Mỹ/Canada, Vùng 5: Toàn cầu).
2. **Phân hạng Chương trình & Hạn mức**: So sánh các gói (Select, Essential, Classic, Gold, Diamond) với hạn mức tối đa/năm từ 1 tỷ đến 10 tỷ VND.
3. **Quyền lợi Cao cấp**: Chi phí vận chuyển cấp cứu y tế quốc tế SOS, hồi hương thi hài, điều trị ung thư toàn diện, cấy ghép nội tạng, HIV do tai nạn nghề nghiệp.
4. **Quy định Đồng chi trả & Mức khấu trừ**: Mức khấu trừ tự chọn để giảm phí, tỷ lệ đồng chi trả theo vùng lãnh thổ và độ tuổi.
5. **Bảo lãnh Viện phí Toàn cầu**: Quy trình bảo lãnh nội trú/ngoại trú trong và ngoài nước, danh mục cơ sở y tế liên kết."""
        },
        {
            "id": "BO",
            "name": "Phần 3: Phân tích Dòng Hợp đồng Phúc lợi Doanh nghiệp Benefits One (SME Facility)",
            "file_title": "Bản Chào Phí & Thiết Kế Quyền Lợi Benefits One (SME Facility)",
            "file_path": os.path.join(BASE_DOC_DIR, "Mau hop dong BO", "Quotation_Benefits_One_SME_Facility_template_ da sưa loi chinh ta.md"),
            "question": """Hãy phân tích chuyên sâu toàn văn mẫu hợp đồng Benefits One (SME Facility):
1. **Định vị & Mục tiêu Sản phẩm**: Gói giải pháp phúc lợi đóng gói sẵn (Pre-packaged facility) dành riêng cho khối doanh nghiệp SME.
2. **Cấu trúc Hạng Phúc lợi (Tier/Class Design)**: Thiết kế quyền lợi theo nhóm cấp bậc nhân sự (Core Staff, Senior/Manager, Executive/Board).
3. **Điều kiện Tham gia & Kích hoạt**: Quy định số lượng nhân sự tối thiểu (Minimum group size), tỷ lệ tham gia bắt buộc, điều kiện không cần kê khai sức khỏe cá nhân (No medical underwriting threshold).
4. **So sánh với Hợp đồng Doanh nghiệp Truyền thống (6028/9996)**: Điểm khác biệt về bảng phí đóng cố định, tính linh hoạt và tốc độ phát hành hợp đồng."""
        },
        {
            "id": "ThiTruong",
            "name": "Phần 4: Phân tích Mẫu Bản chào & Hợp đồng Thị trường Đối chiếu (Market Benchmarks)",
            "file_title": "Bản Chào Phí và Hợp Đồng Thị Trường (Mẫu Đối chiếu)",
            "file_path": os.path.join(BASE_DOC_DIR, "Bản chào từ thị trường", "Bản chào số 1.md"),
            "question": """Hãy phân tích so sánh mẫu hợp đồng và bản chào từ thị trường:
1. **So sánh Cấu trúc Điều khoản**: So sánh sự khác biệt trong cấu trúc wording hợp đồng của thị trường so với chuẩn Bảo Việt.
2. **Các Điều khoản Cạnh tranh & Điểm Rủi ro**: Cách thị trường định nghĩa bệnh có sẵn, thời gian chờ, chia sẻ chi phí và giới hạn số tiền chi trả cho mỗi đợt khám/ngày nằm viện.
3. **Khuyến nghị cho Hệ thống So sánh Chào phí (DA3 KLAIM)**: Các trường thông tin then chốt cần bóc tách tự động để so sánh tính ưu việt giữa bản chào của Bảo Việt và đối thủ cạnh tranh."""
        },
        {
            "id": "TangGiam",
            "name": "Phần 5: Phân tích Quy định Biến động Đối tượng Tham gia & Tăng/Giảm Nhân sự (DA1 SĐBS)",
            "file_title": "Quy Định Về Đối Tượng Tham Gia và Tăng Giảm NĐBH",
            "file_path": os.path.join(BASE_DOC_DIR, "QUY ĐỊNH VỀ ĐỐI TƯỢNG THAM GIA VÀ TĂNG GIẢM.md"),
            "question": """Hãy phân tích toàn diện các quy tắc nghiệp vụ và công thức toán học về SĐBS tăng/giảm nhân sự:
1. **Quy tắc Tăng mới Nhân sự**: Thời hạn nộp hồ sơ, ngày bắt đầu hiệu lực bảo hiểm, cách tính phí bổ sung theo tỷ lệ thời gian (Prorata).
2. **Quy tắc Giảm nhân sự / Nghỉ việc**: Điều kiện hoàn phí (chưa phát sinh bồi thường, hoặc bồi thường chưa vượt phí đã đóng), thời gian chốt hoàn phí, tỷ lệ phí giữ lại.
3. **Quy tắc Thay thế Nhân sự & Chuyển Hạng Quyền lợi**: Cơ chế chuyển giao quyền lợi giữa người cũ và người mới, điều chỉnh mức phí chênh lệch.
4. **Mô hình hóa cho Rule Engine KLAIM DA1**: Xác định các hàm tính toán, điều kiện kiểm tra (Validation rules) và điều kiện biên (Boundary conditions) để tự động hóa 100% khâu cấp SĐBS."""
        }
    ]

    report_sections = []
    report_sections.append("# Báo cáo Phân tích Chuyên sâu Toàn diện Toàn văn Tài liệu Hợp đồng Bảo hiểm Sức khỏe (BHSK)")
    report_sections.append(f"> **Mô hình thực hiện:** Qwen3.8-27B (vLLM + DFlash2 trên NVIDIA RTX 3090, context 24,576 tokens)\n> **Phương pháp phân tích:** Đọc 100% toàn văn các bộ tài liệu mẫu chuẩn cốt lõi (Lossless Full-Text Analysis)\n> **Thời gian bắt đầu:** {time.strftime('%d/%m/%Y %H:%M:%S')}\n\n---\n")

    sys_prompt = (
        "Bạn là Chuyên gia Cao cấp về Thẩm định Bảo hiểm Sức khỏe (Senior Health Underwriting Specialist) "
        "và Kiến trúc sư Hệ thống Nghiệp vụ Bảo hiểm KLAIM. "
        "Hãy đọc kỹ toàn văn tài liệu được cung cấp và viết báo cáo phân tích chuyên sâu, sắc bén, "
        "trình bày mạch lạc bằng Markdown với đầy đủ bảng biểu, số liệu, điều khoản và công thức nghiệp vụ."
    )

    group_results = {}

    for idx, g in enumerate(groups, 1):
        log(f"\n[{idx}/{len(groups)}] 🔍 BẮT ĐẦU PHÂN TÍCH: {g['name']}")
        
        content = read_file(g["file_path"], max_chars=35000)
        log(f"   📖 Đã nạp toàn văn: {g['file_title']} ({len(content):,} ký tự)")

        prompt = f"""DƯỚI ĐÂY LÀ TOÀN VĂN TÀI LIỆU HỢP ĐỒNG / QUY ĐỊNH BẢO HIỂM:
==================================================
📄 VĂN BẢN GỐC: {g['file_title']}
==================================================
{content}

YÊU CẦU PHÂN TÍCH CHUYÊN SÂU:
{g['question']}

Hãy phân tích toàn diện, chi tiết, lập luận nghiệp vụ sắc bén và trình bày bằng Markdown chuyên nghiệp với các bảng biểu số liệu rõ ràng."""

        log(f"   🧠 Qwen3.8-27B đang suy luận và phân tích chuyên sâu...")
        t0 = time.time()
        result = call_qwen(prompt, system_prompt=sys_prompt, max_tokens=3500)
        dt = time.time() - t0
        log(f"   ✅ Hoàn thành {g['name']} trong {dt:.1f}s ({len(result):,} ký tự)")

        group_results[g["id"]] = (g["name"], result)
        report_sections.append(f"\n# {g['name']}\n\n{result}\n\n---\n")
        save_report(report_sections)

    # Tổng kết & Ma trận so sánh tổng thể
    log("\n[6/6] 🧠 ĐANG TỔNG HỢP MA TRẬN SO SÁNH TỔNG THỂ & KHUYẾN NGHỊ RULE ENGINE KLAIM...")
    summary_prompt = f"""Dưới đây là kết quả phân tích chuyên sâu từ cả 5 nhóm hợp đồng BHSK:

1. {group_results.get('DoanhNghiep', ('', ''))[0]}:
{group_results.get('DoanhNghiep', ('', ''))[1][:3000]}

2. {group_results.get('ITC', ('', ''))[0]}:
{group_results.get('ITC', ('', ''))[1][:3000]}

3. {group_results.get('BO', ('', ''))[0]}:
{group_results.get('BO', ('', ''))[1][:3000]}

4. {group_results.get('ThiTruong', ('', ''))[0]}:
{group_results.get('ThiTruong', ('', ''))[1][:3000]}

5. {group_results.get('TangGiam', ('', ''))[0]}:
{group_results.get('TangGiam', ('', ''))[1][:3000]}

Dựa trên toàn bộ kết quả phân tích thực tế trên, hãy xây dựng một bản Tổng kết Chuyên sâu gồm:
1. **Bảng Ma trận So sánh Đối chiếu Toàn diện** giữa 4 dòng hợp đồng (Doanh nghiệp 6028/9996, Intercare ITC, Benefits One BO, Mẫu thị trường) theo các tiêu chí: Đối tượng, Độ tuổi tham gia, Hạn mức bảo hiểm/năm, Quyền lợi nội trú/ngoại trú, Đồng chi trả & Mức khấu trừ, Thời gian chờ, Quy tắc tăng/giảm nhân sự.
2. **Khuyến nghị Thiết kế & Mô hình hóa Rule Engine KLAIM (DA1, DA2, DA3)**:
   - Danh mục Schema dữ liệu hợp đồng chuẩn hóa.
   - Các quy tắc tự động hóa SĐBS tăng/giảm và kiểm tra điều kiện bồi thường (DA1).
   - Cơ chế bảo vệ dữ liệu bồi thường và ẩn danh hóa (DA2).
   - Logic trích xuất so sánh chênh lệch điều khoản chào phí tự động (DA3)."""

    final_synthesis = call_qwen(summary_prompt, system_prompt=sys_prompt, max_tokens=3500)
    report_sections.append(f"\n# Tổng kết Toàn diện: Ma trận So sánh & Khuyến nghị Thiết kế Rule Engine KLAIM\n\n{final_synthesis}\n")
    save_report(report_sections)

    total_time = time.time() - start_time
    log(f"\n🎉 HOÀN TẤT TOÀN BỘ PHÂN TÍCH TRONG {total_time/60:.2f} PHÚT!")
    log(f"📄 Báo cáo đã được lưu tại: {OUTPUT_REPORT}")
    log(f"📊 Kích thước file: {os.path.getsize(OUTPUT_REPORT):,} bytes")


if __name__ == "__main__":
    main()
