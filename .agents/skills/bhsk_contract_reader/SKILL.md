---
name: bhsk_contract_reader
description: >-
  Comprehensive BHSK (Health Insurance / Bảo hiểm Sức khỏe) contract reading, ocr_pro (:8005)
  ingestion, deterministic structural repair, bilingual conflict auditing, and grounded multi-pass
  extraction skill for Qwen3.8-27B on NVIDIA RTX 3090. Use whenever reading, auditing, or
  extracting Vietnamese/bilingual BHSK contracts (6028, 9996, InterCare 6036/6068, Benefits One,
  Quotations, or Endorsements/SĐBS).
---

# BHSK Contract Reader Skill (`bhsk_contract_reader`)

Pipeline đọc hiểu & thẩm định hợp đồng Bảo hiểm Sức khỏe cho **Qwen3.8-27B local**, kết hợp bắt buộc **`ocr_pro` (`http://127.0.0.1:8005`)** + hậu kỳ cấu trúc Python + phân tích đa chặng có chống bịa dữ liệu.

---

## 1. 5 Nhóm định dạng hợp đồng BHSK được hỗ trợ

| Mã họ | Quy tắc nền | Dạng văn bản đặc thù | Mẫu kiểm chứng thực tế |
|---|---|---|---|
| `HD-1` | `6028/QĐ-BHBV` | Schedule KV song ngữ + 8 Phụ lục | `KH Z - Mẫu 6028`, `6028 BHSK KH DOANH NGHIEP.pdf` |
| `HD-2` | `9996/QĐ-BHBV` | Schedule KV song ngữ + Bảng quyền lợi/Phí/CSYT/DSTG/Tổng hợp (`PART I–IX`) hoặc Bản chào | `ISR.VP.D09.ANC.26.HD25.pdf` (95 tr. scan), `VP.2025.31775_GE VERNOVA.pdf` (152 tr. digital) |
| `HD-3` | `6036/QĐ-BHBV` (InterCare Tổ chức ≥ 3 NV) | KV 2 cột + Bảng 5 gói quốc tế (`Select..Diamond` / `Vùng 1..5`) | `6068 PL7.pdf` (20 tr. scan hỏng text layer) |
| `HD-4` | `6036/QĐ-BHBV` (InterCare Cá nhân / < 3 NV) | Chia `ĐIỀU 1..20` + Phụ lục 1 (có bảng dàn phẳng + giới hạn `/năm` & `/cả đời`) | `6068 PL5.pdf` (9 tr. scan hỏng text layer) |
| `HD-5` | `Benefits One` (nền `6028`) | Schedule KV cột `:` + Phụ lục A | `Quotation_Benefits_One_SME_Facility...md` |
| `SDBS` | Sửa đổi bổ sung | Văn bản ngắn 1–3 trang kèm bảng `Add/Del`, `Adjusted premium` dạng `(4,630,912)` | `1.1 Mẫu SĐBS đã phát hành (tăng + giảm) - mẫu 1.pdf` |

---

## 2. Quy trình 3 Tầng (`ocr_pro` → Hậu kỳ Python → Qwen3.8 Đa chặng)

1. **Tầng 0 (`BhskOcrClient`):**
   - Gọi `ocr_pro` (`POST /ocr`, tự động chia batch `pages="1-10"` + ghép bằng `POST /ocr/assemble` cho PDF dày như 95–152 trang), hỗ trợ cache theo `sha256`, giữ nguyên khả năng đọc thẳng `.json` đã OCR hoặc `.md`.
2. **Tầng 1 (`preprocess_ocr_result`):**
   - **Tách bảng bị dính ranh giới:** Tách các chuỗi `table_id` khi gặp `PART V/VI/VII/VIII/IX` (kể cả OCR lỗi `PART VÌ`, `PHAN VĨ`, `SUMMATY`), hoặc `3. BẢO HIỂM NHA KHOA` / `4. BẢO HIỂM TAI NẠN CÁ NHÂN`.
   - **Khử nhân bản `colspan=N` & nhiễu biên:** Gộp các hàng tiêu đề/ghi chú bị lặp 6 cột (trong `6068 PL7`) thành banner gọn; loại bỏ cột nhiễu đóng dấu biên (`.Ở * S.6` trong `6068 PL5`); tách header gộp (`Gold Diamond`).
   - **Dựng lại bảng dàn phẳng từ `bbox`:** Tự động gom các khối rời theo hàng ngang và tâm cột `x_center` (sửa lỗi đảo dòng `168.000.009` vs `105.000.000` trên trang nghiêng ở `6068 PL5` tr. 7).
   - **Kiểm định song ngữ, số OCR nghi ngờ & toán học:**
     - `MAU_THUAN_SONG_NGU`: Bắt lệch giá trị Anh vs Việt (như `36,000,000/ 30.000.000`) nhưng **không bắt nhầm** cặp đồng thời `/năm` + `/cả đời` (`21.000.000 /năm 105.000.000 /cả đời`).
     - `OCR_NGHI_NGO`: Kiểm tổng ngang hàng ở bảng phí/tổng hợp (phát hiện `'6 317'` + `'LL 519,354,895'` trên tr. 95 `HD25`), kiểm định dạng tiền VND lỗi (`10.500.000.00`), ký tự số dính chữ (`STBH7`), thời gian chờ bất thường (`635 ngày`), và tính sẵn thống kê Python cho DSTG khổ lớn thay vì đưa 300KB vào LLM.
     - `MERGED_CELL_CROSS_PAGE`: Gắn cờ các hàng nối trang bị trống cột giá trị do merge dọc (Nha khoa tr. 57 `HD25`).
3. **Tầng 2–3 (`BhskContractAnalyzer` + Agent Tools):**
   - Chia làm 3 pass gọn dưới trần context và dưới `8192` output tokens: Pass 1 (Thông tin chung, Điều kiện, Thời gian chờ, SĐBS, Điều khoản/Loại trừ) → Pass 2 (Ma trận quyền lợi, Tài chính, Mục cần xác nhận) → Pass 3 (Đánh giá rủi ro).
   - Xuất **JSON chuẩn hóa** (`_bhsk_extracted.json`) + **Báo cáo Markdown** (`_bhsk_report.md`) đặt mục **Cần người kiểm tra xác nhận** lên đầu.

---

## 3. Sử dụng trong Python & Agent CLI

```python
from agent.bhsk import analyze_bhsk_contract_file

res = analyze_bhsk_contract_file(
    r"D:\ho_so_hop_dong_mau\ISR.VP.D09.ANC.26.HD25\ISR.VP.D09.ANC.26.HD25.pdf",
    output_dir=r".\outputs\hd25",
)
print(res["classification"])
print("Cảnh báo:", len(res["stage1_warnings"]))
print(res["saved_files"])
```

Trong `tools/qwen_agent_cli.py`, các tool khả dụng qua `@tool`:
- `bhsk_inspect_contract(file_path, pages="", dpi=200)`
- `bhsk_read_section(file_path, section="benefit_tables", pages="", max_chars=24000)`
- `bhsk_analyze_contract(file_path, output_dir="", pages="", run_llm=True, dpi=200)`
