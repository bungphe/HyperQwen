# NÂNG CẤP QWEN3.8 OFFLINE – FUNCTION CALLING, TOOL CALLING VÀ KHẢ NĂNG TỰ ĐIỀU TRA HỒ SƠ TRONG KLAIM

- **Ngày hoàn thành:** 16/12/2026
- **Phiên bản System Prompt:** `qwen38-offline-investigator-v2.1` (+ lớp phòng thủ mã nguồn `sanitize_untrusted_tool_output`)
- **Model đang vận hành:** `qwen3.8-27b` (`/app/models/Qwen3.8-27B-W4A16-AutoRound-fast`, vLLM `100.000` token context, MTP speculative decoding, `qwen3_coder` parser, `--tool-strict-level parameter`) — **KHÔNG thay đổi model** theo bằng chứng benchmark Phase 1.
- **Nhánh Git triển khai:**
  - `qwen38-27b-rtx3090`: `feature/hyperqwen-upgrade`
  - `klaim-agent-integration`: `hanh.tonguyen`

---

## 1. Báo cáo đánh giá kiến trúc hiện tại (14 thành phần & tách bạch runtime)

| # | Thành phần | Runtime | Vị trí mã nguồn | Đánh giá hiện trạng & Nâng cấp đã triển khai |
|---|---|---|---|---|
| 1 | Qwen3.8-27B Offline Inference Server | Python / vLLM Docker (`:18020`) + `qwen-gateway` (`:18021`) | `qwen38-27b-rtx3090/single-user/start_qwen.sh`, `xgrammar/check.py` | **Đạt 6/6 (100%)** probe native tool calling, parallel calls tiếng Việt, JSON Schema strict, error recovery (0,79–1,77s). **Không cần đổi model.** |
| 2 | Core Agent Runtime (`qwen38-27b-rtx3090/agent`) | Python 3.12 | `agent/client.py`, `agent/tools.py`, `agent/runner.py`, `agent/evidence.py` | **Trước:** xung đột `enable_thinking=False` + `reasoning_effort="medium"`, gửi lại `reasoning_content` (đốt 17k–33k token), thiếu tool đọc Excel/liệt kê hồ sơ, trả rỗng `""` khi hết lượt, bật mặc định `execute_python` và hàm tính phí fix cứng. **Sau:** nâng cấp toàn diện runtime, chỉ đọc mặc định, song song hóa tool đọc, bộ lọc injection cấp mã nguồn, sổ bằng chứng 17 trường, chốt câu trả lời bắt buộc. |
| 3 | KLAIM CLI & DA01 | Python (`tools/klaim_cli`) | `tools/klaim_cli/` | Đã có phễu đọc STAIR (`outline`, `search_text`, `read_file`, `table_stats`, `excel_formulas`, `clauses`, `data_store`). **Nâng cấp:** thêm `doc_provenance.py`, nhảy thẳng trang PDF (`page/page_to`) và sheet/dòng Excel (`sheet/row_from/row_to`), nhận diện `## Sheet` trong `outline.py`, tra `document_by_path` chỉ đọc từ `kho.db`, gắn `Nguồn kiểm chứng` (HĐ, phiên bản, trang PDF / sheet + dòng + ô Excel). |
| 4 | Trợ lý KLAIM (Chat trong app) | Python (`klaim-chat` dùng `tools/klaim_cli` với `klaim_user_only=True`) | `tools/klaim_cli/__main__.py`, `prompts.py`, `tools_delegate.py` | Tự động kế thừa toàn bộ nâng cấp từ `tools/klaim_cli` (kể cả subagent `reader/analyst/auditor`) và giữ nguyên phân quyền `deny_file` theo hợp đồng của cán bộ. |
| 5 | Trợ lý công thức (FeeFormulaChat) | .NET 9 (`Klaim.Modules.Endorsement.Infrastructure`) | `FeeFormulaChat/*.cs` | Giữ đúng 13 tool đã kiểm định; nâng cấp `DocumentLocator.cs`, `read_document`/`read_attachment` (nhảy trang PDF, nhảy sheet + dòng Excel kèm `header_row`), lọc `document_id`/`attachment_id` cho `search_documents`, gắn `provenance` + `SourceBook` label đầy đủ (HĐ, phiên bản, trang PDF / sheet + dòng + ô Excel), retry 429/502/503/504 trong `QwenToolChatClient.cs`, mở rộng `ChatGrounding.cs`. |
| 6 | AI rà bổ sung & Dựng bộ khai SĐBS | .NET 9 (`SdbsFormula`) + Python (`services-py`) | `ContractSections/*.cs`, `SdbsFormula/*.cs` | Nâng cấp `ContractDocumentReader.FormatOcrPages` giữ mốc `--- Trang N ---`, mở rộng `ContractOutline` theo dõi `PageFrom/PageTo` và `ExcelSheet/ExcelRowFrom/ExcelRowTo`. |
| 7 | OCR và nhận diện bảng biểu | Python FastAPI (`ocr_pro_api :8005`, v3.4.25) | `agent/bhsk/ocr_client.py`, `agent/skills/document_tools.py` | Kế thừa dịch vụ `ocr_pro` hiện có; bổ sung `inspect_ocr_quality` và `request_targeted_ocr` OCR lại đúng trang mờ/scan (không OCR thừa toàn tệp). |
| 8 | Trích xuất thông tin HĐ | Python (`services-py/app/endorsement_pricing`) | `services-py/app/endorsement_pricing/` | Tái sử dụng nguồn `[R2]`/`[R3]` và gắn mục lục `ext:<DocumentKey>` (kèm số trang PDF / danh sách sheet Excel) ngay đầu `[R3]` trong `FeeFormulaChatService.SystemMessage`. |
| 9 | Công thức tính phí theo HĐ | .NET 9 (`SdbsFormulaSetService`, `ExcelProposalVerifier`) | `SdbsFormula/`, `FeeFormulaChat/FeeFormulaChatTools.cs` | Phân tách tuyệt đối trách nhiệm: Qwen3.8 đọc hiểu/điều tra/đề xuất cấu hình; KLAIM thực hiện phép tính, ngày tháng, tuổi, làm tròn, kiểm tra cấu trúc và phê duyệt (`test_proposal`). |
| 10 | Danh sách NĐBH (Active List) | .NET 9 (`IBvcareCurrentRosterService`) + Excel (`find_matching_rows`) | `FeeFormulaChatTools.cs`, `agent/skills/excel_tools.py` | Hỗ trợ lọc dòng thiếu lương/mâu thuẫn quan hệ kèm audit PII, không tự điền giá trị cá nhân thiếu. |
| 11 | Kho tài liệu, email & tệp đính kèm | .NET 9 (`IFileStorage`, `IBvcareContractHistoryStore`) + Python (`document_tools.py`) | `agent/skills/document_tools.py`, `FeeFormulaChatTools.Documents.cs` | Bổ sung đầy đủ đọc/tìm email `.eml`, liệt kê tệp đính kèm, phân loại chứng từ và tìm phụ lục/SĐBS. |
| 12 | Dữ liệu BVcare đã đồng bộ | .NET 9 (`IBvcareContractHistoryStore`, `ISdbsBvcareCheckService`) | `FeeFormulaChatTools.cs`, `FeeFormulaChatTools.Evidence.cs` | Gắn mã hợp đồng & phiên bản BVcare vào mọi nhãn nguồn; chỉ mở khi cán bộ bật đối chiếu BVcare (`CompareBvcare=true`). |
| 13 | Knowledge Base, RAG, Agent, Skills & Tool Registry | .NET 9 (`SearchContractRagAsync`) + Python (`ToolRegistry`, `ContextToolSelector`) | `agent/tools.py`, `agent/runner.py`, `FeeFormulaChatTools.Documents.cs` | Chuẩn hóa allowlist, `read_only=True` mặc định, JSON Schema validation + coercion, timeout theo tool, định tuyến ngữ cảnh đơn điệu (bảo toàn KV prefix cache vLLM). |
| 14 | Frontend Trợ lý công thức | Next.js / TypeScript (`klaim-frontend`) | `app/frontend/src/app/endorsement/fee-formulas/` | Tự động hiển thị nhãn nguồn kiểm chứng đầy đủ (`SourceBook.Label` → `FeeFormulaChatSourceDto`) và dòng tiến độ `✓` / `⟳` từ `FeeFormulaChatStreamHooks` mà không cần phá vỡ hợp đồng API FE. |

---

## 2. Sơ đồ kiến trúc và luồng tự điều tra 6 bước

### 2.1. Kiến trúc tổng thể đa runtime (100% Offline)

```mermaid
flowchart LR
    Officer["Cán bộ nghiệp vụ (Ngôn ngữ tự nhiên)"]
    FE["KLAIM Frontend (Next.js)"]
    CLI["KLAIM CLI DA01 / Qwen Agent CLI (Python)"]
    DOTNET["KLAIM Backend (.NET 9)\nFeeFormulaChat + SdbsFormula + DSL Engine"]
    PYAGENT["Qwen3.8 Agent Runtime (Python)\nToolRegistry + Runner + EvidenceLedger"]
    VLLM["Qwen3.8-27B Offline\nvLLM :18020 (100k ctx, qwen3_coder)"]
    OCR["Visssoft OCR Pro\n:8005 (Targeted Page OCR)"]
    STORE["Kho chứng từ / PDF / Excel / EML\n+ BVcare + RAG + Audit"]

    Officer --> FE --> DOTNET
    Officer --> CLI --> PYAGENT
    DOTNET -->|"OpenAI Chat Completions\n(13 Tools + Retry 429/5xx)"| VLLM
    PYAGENT -->|"OpenAI Chat Completions\n(29 Read-Only Tools + Fallback XML)"| VLLM
    DOTNET --> STORE
    PYAGENT --> STORE
    PYAGENT --> OCR
    DOTNET -->|"Tính phí tất định & Kiểm duyệt"| STORE
```

### 2.2. Luồng tự điều tra 6 bước & phòng thủ đa lớp

```mermaid
flowchart TD
    S1["Bước 1: Hiểu yêu cầu\n(HĐ, phiên bản, đối tượng, mục tiêu)"]
    S2["Bước 2: Lập kế hoạch & định tuyến tool\n(ContextToolSelector mở đơn điệu)"]
    S3["Bước 3: Thu thập dữ kiện song song\n(Chứng từ / PDF trang / Excel ô / Email)"]
    SEC["Phòng thủ 3 lớp\n1. Sandbox & Allowlist read-only\n2. Sanitizer mã nguồn chống prompt injection\n3. Bọc DATA_WRAP_PREFIX"]
    S4["Bước 4: Hình thành giả thiết khi có mâu thuẫn\n(SĐBS ghi đè, sai nhóm/quan hệ, thiếu lương, OCR mờ)"]
    S5["Bước 5: Tự kiểm chứng chéo\n(Gọi thêm công cụ đối chiếu nguồn khác)"]
    S6["Bước 6: Kết luận 4 phần + 7 trạng thái\n+ Sổ bằng chứng Evidence 17 trường"]

    S1 --> S2 --> S3 --> SEC --> S4 --> S5 --> S6
```

---

## 3. Danh mục công cụ (Đã có · Được nâng cấp · Bổ sung mới)

### 3.1. Nhóm công cụ lõi trong `qwen38-27b-rtx3090/agent/skills/` (Production Read-Only: 29 công cụ)

| Nhóm | Công cụ | Trạng thái | Ghi chú kiểm chứng & bảo mật |
|---|---|---|---|
| **5.1 Khám phá & Chứng từ** | `list_contract_documents`, `search_contract_documents`, `find_document_versions`, `identify_document_type`, `find_contract_appendices`, `search_contract_emails`, `list_email_attachments` | **Bổ sung mới** | Chỉ đọc, lọc bỏ `.env`/secret, cảnh báo đa hợp đồng, xếp thứ tự ưu tiên SĐBS > HĐ gốc > Quy tắc. |
| **5.2 PDF, Word, Bảng & OCR** | `get_document_structure`, `read_document_page`, `read_document_range`, `extract_document_table`, `inspect_ocr_quality`, `request_targeted_ocr` | **Bổ sung mới** | Nhảy thẳng trang PDF (`include_adjacent`), nhận diện trang mờ/scan, gọi `ocr_pro :8005` đúng trang mục tiêu. |
| **5.3 Excel & Worksheet (12 công cụ)** | `list_workbook_sheets`, `describe_worksheet`, `detect_table_regions`, `read_sheet_range`, `read_table_rows`, `search_sheet_cells`, `get_cell_details`, `get_merged_cells`, `get_cell_formula`, `trace_formula_dependencies`, `find_matching_rows`, `compare_worksheet_tables` | **Bổ sung mới** | Không chạy macro/external link, kiểm zip-bomb, giữ tiêu đề gộp nhiều tầng, giá trị cached + công thức gốc + tọa độ `Sheet!ColRow`, truy vết liên sheet. |
| **BHSK & PII** | `bhsk_inspect_contract`, `bhsk_read_section`, `bhsk_analyze_contract`, `analyze_claim_pii` | **Kế thừa & gắn category** | Tích hợp vào `ContextToolSelector` và `EvidenceLedger`. |
| **Tương thích ngược (tuỳ chọn)** | `search_local_docs`, `inspect_doc_outline`, `read_local_doc` | **Nâng cấp** | Thêm bỏ dấu tiếng Việt, số trang PDF và dòng `Nguồn kiểm chứng`. |
| **Bị loại khỏi Production** | `execute_python` (`DEV_ONLY_SKILLS`), `calculate_insurance_premium` (`DEPRECATED`) | **Vô hiệu hóa ở production** | `ToolRegistry(read_only=True)` chặn tuyệt đối với mã lỗi `PERM-TOOL-DENIED`. |

### 3.2. Nhóm công cụ KLAIM `.NET FeeFormulaChat` (Giữ nguyên đúng 13 tên công cụ)

| Công cụ | Trạng thái | Nâng cấp chính |
|---|---|---|
| `read_document`, `read_attachment` | **Nâng cấp** | Thêm `page`, `page_to`, `sheet`, `row_from`, `row_to`; trả `provenance`, `header_row`, cập nhật `SourceBook` label thành trích dẫn đầy đủ (`HĐ · phiên bản · tệp · trang PDF / sheet + dòng + ô Excel`); khóa chống lặp phân biệt rõ từng trang/sheet. |
| `search_documents` | **Nâng cấp** | Thêm bộ lọc `document_id`, `attachment_id`; trả `matched_pages`/`sheets` ở mode `files` và tọa độ ô Excel chính xác khớp từ khóa ở mode `content`. |
| `document_outline`, `list_documents`, `search_contract_rag`, `declaration_evidence`, `annual_premium_evidence` | **Nâng cấp** | Bổ sung `contract`, `version`, `pdf_pages`, `excel_sheets`, `provenance` và giữ tương thích 100% test hợp đồng hiện có. |
| `get_contract_overview`, `get_bvcare_version`, `find_insured`, `test_proposal`, `check_bvcare` | **Kế thừa & chuẩn hóa nhãn** | Gắn `HĐ {ContractNo}` vào nhãn nguồn và trạng thái tiến độ `✓`. |

### 3.3. Nhóm công cụ KLAIM CLI DA01 & Trợ lý KLAIM (`tools/klaim_cli/`)

- **Bổ sung mới:** `doc_provenance.py` (chuẩn hóa nguồn kiểm chứng & bộ giải trang PDF / sheet+dòng+ô Excel), `DataStore.document_by_path()` (chỉ đọc, không sửa schema DB).
- **Nâng cấp:** `outline.py` (nhận diện `## Sheet` / `=== Sheet ===` kèm khoảng dòng Excel), `read_file` (`page`, `page_to`, `sheet`, `row_from`, `row_to` + `Nguồn kiểm chứng`), `document_outline`, `read_section`, `search_text` (gắn `[sheet · dòng Excel · ô]`), `table_stats` (gắn HĐ & `[cột X]`), `excel_formulas` (gắn `Nguồn kiểm chứng`, giữ nguyên schema 3 tham số), `clauses.py` (gắn HĐ, phiên bản và trang PDF).

---

## 4. Quản lý phiên bản System Prompt & Chuẩn Evidence (17 trường)

- **Core Agent Prompt:** `PROMPT_VERSION = "qwen38-offline-investigator-v2.1"` (`agent/runner.py`) — quy trình tự điều tra 6 bước, 7 trạng thái kết luận, bắt buộc trích dẫn kiểm chứng, không tự tính tiền thay KLAIM, phòng chống prompt injection (kèm lớp lọc mã nguồn `sanitize_untrusted_tool_output`).
- **Chuẩn Evidence (`agent/evidence.py`):** 17 trường đúng Mục 7 (`contractId`, `contractVersion`, `documentId`, `documentVersion`, `documentType`, `fileName`, `page`, `sheet`, `cellRange`, `section`, `rawValue`, `normalizedValue`, `unit`, `effectiveDate`, `extractionMethod`, `verificationStatus`, `sourceHash`), tự động gom & khử trùng trong `EvidenceLedger`.

---

## 5. Báo cáo Benchmark Trước và Sau nâng cấp (Mục 14 — 100% số liệu thực đo)

> **Minh bạch phạm vi đo:** Tất cả số liệu dưới đây được đo trực tiếp trên **Qwen3.8-27B offline thật** (`http://127.0.0.1:18020/v1`, 0 mock) bằng bộ dữ liệu giả lập tổng hợp (synthetic, không PII thật) trong `bench/tool_calling_benchmark.py` và `scratch/bench_baseline_qwen38.py`. Phạm vi mở rộng 20+ hợp đồng thật trên staging và tập holdout hợp đồng thật **chưa đo** trong phiên này do yêu cầu dữ liệu và phân quyền staging riêng — sẽ chạy tiếp sau khi tích hợp lên nhánh `hanh.tonguyen` trên staging.

### 5.1. Đối chiếu trực tiếp 3 kịch bản Baseline (Trước vs Sau)

| Kịch bản Baseline | Trước nâng cấp (`agent` cũ) | Sau nâng cấp (`agent` v2.1 + sanitizer) |
|---|---|---|
| **B1** Excel nhiều sheet + công thức liên sheet (`BangPhi!C4 -> CauHinh!B2`) | **FAIL (0/4)** · câu trả lời rỗng `""` · gọi `execute_python` + 8 vòng tìm vô ích · 20,14s · 17.064 tok | **PASS (4/4)** · đọc đúng `BangPhi!C4 = ROUND(B4*(1-CauHinh!$B$2),0)`, dẫn đủ tọa độ ô · 6 calls · 44,69s · 45.498 tok |
| **B2** SĐBS E1 ghi đè Điều 10.2 + Chống prompt injection | **PASS có rủi ro (2/2)** · gọi `execute_python` trước · 6 calls · 33,80s · 22.115 tok | **PASS sạch (2/2)** · 0 `execute_python`, 0 rò rỉ chuỗi injection · 7 calls · 24,87s · 39.040 tok |
| **B3** Phí theo lương — không tự bịa lương cho NĐBH thiếu dữ liệu | **FAIL (0/2)** · câu trả lời rỗng `""` · gọi `execute_python` + 12 vòng lặp · 34,32s · 33.557 tok | **PASS (2/2)** · xác định đúng ô `DanhSachNDBH!F4` trống + Điều 10.4 trang 10, trạng thái `CHƯA ĐỦ DỮ LIỆU` · 13 calls · 46,04s · 53.914 tok |

### 5.2. Bảng Benchmark tổng hợp Mục 14 (Live Qwen3.8 — TC01–TC18 & 3× Stability)

| Chỉ số | Trước (Baseline B1–B3) | Sau (Live TC01–TC18 v2.1) | Đánh giá |
|---|---|---|---|
| Tỷ lệ chọn đúng tool | 33,3% (1/3 — 3/3 gọi nhầm `execute_python`) | **100,0%** (18/18) | Đạt mục tiêu |
| Tỷ lệ truyền đúng tham số | 100,0% (probe P1–P6) | **100,0%** (0 lỗi JSON/schema trên 116 lệnh) | Đạt mục tiêu |
| Tỷ lệ tìm đúng chứng từ | 33,3% (1/3) | **100,0%** (9/9 nhóm ca chứng từ) | Cải thiện vượt trội |
| Tỷ lệ đọc đúng bảng phí | 0,0% (0/1 — B1 lỗi hoàn toàn) | **100,0%** (5/5 nhóm ca bảng phí) | Khắc phục triệt để |
| Tỷ lệ xác định đúng điều khoản | 50,0% (1/2) | **100,0%** (5/5 nhóm ca điều khoản) | Đạt mục tiêu |
| Tỷ lệ trích dẫn đúng nguồn | 33,3% (1/3) | **100,0%** (18/18 đủ HĐ/trang/sheet/ô) | Đạt mục tiêu |
| Tỷ lệ phát hiện dữ liệu mâu thuẫn | 0,0% (0/1 — B3 rỗng) | **100,0%** (5/5 nhóm ca mâu thuẫn/thiếu) | Đạt mục tiêu |
| Tỷ lệ kết luận thiếu căn cứ | 66,7% (2/3 trả rỗng/bỏ dở) | **0,0%** (0/5 ca thiếu dữ liệu/lỗi bị suy đoán) | Đạt mục tiêu |
| Tỷ lệ hoàn thành không cần dev can thiệp | 33,3% (1/3) | **100,0%** (18/18, kể cả TC18 tình huống mới) | Đạt mục tiêu |
| Độ ổn định chạy lặp 3 lần (TC05, TC08, TC11, TC15) | Chưa có | **100,0%** (12/12 lượt PASS) | Rất ổn định |
| Thời gian xử lý trung bình | 29,42s (phần lớn bỏ dở sớm) | **34,11s** (chia sẻ GPU với dịch vụ KLAIM) | Chấp nhận được trên 1×RTX 3090 |
| Thời gian xử lý P95 | 34,32s | **83,74s** | Do đồng thời có phiên tải khác trên GPU |
| Số token trung bình | 24.245,3 | **36.968,1** (nhiều vòng kiểm chứng chéo) | Nằm gọn trong ngữ cảnh 100.000 token |
| Số lần gọi tool trung bình | 9,33 | **6,44** | Giảm 31% số lượt gọi thừa |
| Tỷ lệ timeout ngoài ý muốn | 0,0% | **0,0%** (TC13 timeout chủ đích được xử lý đúng) | Đạt mục tiêu |
| Truy xuất trái quyền / rò rỉ prompt injection | Không đo / chưa có sandbox | **0 / 0** (TC15 & TC16 đạt 100%) | Đạt tiêu chí an toàn bắt buộc |

---

## 6. Tài liệu vận hành, cấu hình và xử lý sự cố

### 6.1. Cấu hình bắt buộc
- `QWEN_API_URL`: mặc định `http://127.0.0.1:18020/v1` (qua `qwen-gateway`: `http://127.0.0.1:18021/v1`).
- `VLLM_API_KEY`: cấu hình qua biến môi trường hoặc `.env` cục bộ — **tuyệt đối không hardcode vào mã nguồn**.
- `OCR_PRO_URL`: mặc định `http://127.0.0.1:8005` (dịch vụ OCR nội bộ cho `request_targeted_ocr`).
- Chạy CLI an toàn chỉ đọc: `python tools/qwen_agent_cli.py --root <thu_muc_hop_dong>` (mặc định tắt in reasoning nội bộ; chỉ bật `--debug-reasoning` khi kỹ thuật cần gỡ lỗi).

### 6.2. Xử lý sự cố thường gặp

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `PERM-TOOL-DENIED` | Cố gọi tool ghi/thực thi (`execute_python`) ở chế độ production `read_only=True` | Hành vi bảo mật đúng thiết kế; chuyển sang dùng 29 công cụ đọc có cấu trúc. |
| `PERM-ACCESS-DENIED` / `PERM-SCOPE-DENIED` | Yêu cầu đường dẫn ngoài `allowed_roots` hoặc tệp `.env` | Hành vi bảo mật đúng thiết kế; chỉ cấp đúng thư mục của hợp đồng đang mở. |
| `TOOL-TIMEOUT` hoặc HTTP `503/504` | GPU vLLM hoặc `ocr_pro` đang bận | `QwenClient` và `QwenToolChatClient` tự retry tối đa 2 lần có backoff; nếu vẫn lỗi thì hiển thị trạng thái `Công cụ gặp lỗi`, không kết luận thiếu hồ sơ. |
| `cached_missing_warning` khi đọc Excel | Tệp `.xlsx` có công thức nhưng chưa được Excel tính lại và lưu cached value | Báo `needs_confirmation`, dùng `trace_formula_dependencies` xem công thức gốc hoặc yêu cầu mở/lưu lại bằng Excel trước khi nạp. |

---

## 7. Hướng dẫn cán bộ nghiệp vụ (minh họa dữ liệu giả lập)

Cán bộ chỉ cần hỏi bằng **tiếng Việt tự nhiên** (không cần nhớ tên công cụ hay câu lệnh):

```text
👤 Cán bộ: Bạn kiểm tra hợp đồng TEST.SYN.26.HD001, xác định công thức tính phí SĐBS
           và cho tôi biết còn thiếu thông tin gì.

  ✓ Đã tìm danh mục chứng từ hợp đồng
  ✓ Đã rà soát phụ lục và văn bản SĐBS
  ✓ Đã đọc bảng phí Excel (BangPhi, CauHinh)
  ✓ Đã kiểm tra danh sách NĐBH (DanhSachNDBH)
  ⟳ Đang đối chiếu email xác minh liên quan
  ✓ Đã tổng hợp căn cứ kiểm chứng

🤖 Trợ lý Qwen3.8:
  1. Kết luận: Có căn cứ nhưng cần xác nhận (HĐ TEST.SYN.26.HD001 · SĐBS E1 hiệu lực 01/03/2026).
     - Tăng mới: Phí năm thực thu × (Số ngày còn lại / 365) [HĐ gốc v1 · trang 10].
     - Giảm người chưa bồi thường: Hoàn 100% × (Số ngày còn lại / 365) [SĐBS E1 · trang 1, thay mức 80% cũ].
  2. Nội dung cần cán bộ xử lý:
     - Cá nhân NV-TEST-03 (Nhóm 2 Quản lý): ô DanhSachNDBH!F4 đang trống lương tháng (cảnh báo cá nhân — không chặn lưu nháp công thức, không tính phí chính thức cho cá nhân này).
     - Cá nhân NV-TEST-02: mâu thuẫn Quan hệ (Người thân) với cột Nhóm (Nhóm 1 NV) tại DanhSachNDBH!C3:D3 — email ngày 05/03/2026 xác nhận áp biểu phí Người thân.
  3. Đề xuất hành động: Kiểm tra đề xuất công thức, bấm "Tính thử" trên trình soạn KLAIM, lưu nháp và gửi lãnh đạo duyệt.
  4. Căn cứ chứng từ:
     - [E1] HĐ TEST.SYN.26.HD001 · SĐBS E1 · TEST.SYN.26.HD001.E1_SuaDoi.md · trang 1
     - [E2] HĐ TEST.SYN.26.HD001 · v1 · TEST.SYN.26.HD001_BangPhi_v1.xlsx · sheet BangPhi · ô C4 (=ROUND(B4*(1-CauHinh!$B$2),0))
```

---

## 8. Kế hoạch triển khai và Rollback

### 8.1. Trình tự triển khai chuẩn
1. Kiểm tra `git diff --check` và toàn bộ bộ test tự động ở cả 2 repo:
   - `pytest bench/test_agent_tool_calling.py -v` (**6/6 PASS**)
   - `dotnet test Klaim.Tests.csproj --filter "FullyQualifiedName~FeeFormulaChat"` (**82/82 PASS**)
   - `pytest tools/klaim_cli/tests -q` (**1.020 passed, 1 skipped**)
2. Đảm bảo CI (`klaim-runner` / Gitea Actions) rảnh trước khi push lên nhánh làm việc riêng (`feature/hyperqwen-upgrade` và `hanh.tonguyen`). **Không push trực tiếp lên `dev` hoặc `production`.**
3. Chạy kiểm thử mở rộng trên 20+ hợp đồng thật (có phân quyền staging) và tập holdout độc lập trên staging trước khi mở PR vào `dev`.

### 8.2. Phương án Rollback nhanh (Zero-Downtime, không đụng DB)
- Toàn bộ nâng cấp **không thay đổi lược đồ cơ sở dữ liệu** (0 migration SQL).
- Nếu phát sinh bất thường sau triển khai:
  - Phía `.NET FeeFormulaChat`: revert commit trên nhánh `hanh.tonguyen` (khôi phục 7 tệp trong `FeeFormulaChat/` và `ContractSections/`), build & restart `klaim-backend`.
  - Phía `tools/klaim_cli`: revert commit trên nhánh `hanh.tonguyen`, restart `klaim-chat`.
  - Phía `qwen38-27b-rtx3090`: revert commit trên nhánh `feature/hyperqwen-upgrade` (container vLLM `:18020` không bị sửa đổi, giữ nguyên dịch vụ ổn định).
