# Báo cáo điều tra & kiểm chứng Qwen3.8 · Thẩm định điều khoản trong bảng OCR

- **Ngày thực hiện:** 17/12/2026
- **Mã phiên bản & hạ tầng xác minh:**
  - Checkout `D:/projects/qwen38-27b-rtx3090`: nhánh `feature/hyperqwen-upgrade`, commit nền `fbad94b`
  - Container đang chạy: `qwen38-27b-rtx3090-single-1`, image `ghcr.io/syv-ai/hyperqwen:latest` (`sha256:f706b092aabb156c23fe98c312ba7912fb8dbc0c107d4f152382113e33762f1c`, build `2026-12-06T01:01:36Z`)
  - Runtime suy luận: `vLLM 0.32.0` (V1 EngineCore, MTP `num_spec_tokens=3`, `max_model_len=100000`, `max_num_seqs=2`, `max_num_batched_tokens=2048`, `enable_prefix_caching=True`, `CUDAGraphMode.FULL_AND_PIECEWISE`), `xgrammar 0.2.9.dev25+gfa893f0cc`, `llguidance 1.7.6`
  - Mô hình: `qwen3.8-27b` (`/app/models/Qwen3.8-27B-W4A16-AutoRound-fast`, `Qwen3_5ForConditionalGeneration`, W4A16 AutoRound + KV cache `int8_per_token_head`)
  - Khớp image vs checkout: SHA-256 `single-user/start_qwen.sh` (`f71df3d2...`) và `docker/entrypoint.sh` (`f76aa7e9...`) trong container khớp **100%** với checkout cục bộ (`docker-compose.override.yml` chỉ gắn đè `docker/overrides/authenticate.py`).
  - `bench/api_smoke.py` chạy trực tiếp `:18020`: **`12 / 12 passed`** (`59s`, gồm `t_greedy_det`, `t_seed`, `t_json_schema`, `thinking`, `20k-token prompt`, `thinking_token_budget`).
- **Phạm vi tuân thủ tuyệt đối:**
  - Chỉ bổ sung/sửa bộ phát lại, kiểm thử hồi quy và tài liệu thuộc `D:/projects/qwen38-27b-rtx3090` (**6 tệp** trong `bench/` và `docs/`).
  - **Không sửa `agent/client.py`** vì đã chứng minh đường gọi `.NET` (`QwenToolChatClient` → `qwen-gateway :18021` → `vLLM :18020`) không đi qua Python client (chỉ kiểm chứng đối chiếu chỉ đọc `_build_payload` trong `pytest`).
  - **Không sửa KLAIM, `.NET`, lời nhắc KLAIM, OCR, bộ đọc bảng, `qwen-gateway`, cấu hình container đang chạy hay cổng `3123`.**
  - **Không lưu nội dung hợp đồng, đầu ra thô, suy luận nội bộ, PII hay khoá API vào log/JSON.** Không tái sử dụng phản hồi đã lưu.

---

## 1. Xác minh đường truyền thực tế & tách nguyên nhân 3 lớp

| Thành phần | Kết quả kiểm chứng |
|---|---|
| Đường gọi thực tế `.NET` (`QwenToolChatClient.BuildAsync`) | `http://host.docker.internal:18021/v1/chat/completions` (`qwen-gateway`) → `http://host.docker.internal:18020/v1/chat/completions` (`vLLM 0.32.0`). Không đi qua `agent/client.py`. |
| Mã băm trước/sau Gateway | `req_sha = 589dc064cb7459ab` chuyển tiếp nguyên byte qua `qwen-gateway`; ở đơn luồng nhàn rỗi (`C=1`), phản hồi qua `:18021` và `:18020` trùng từng byte (`resp_sha = 6222bcc2ac5a7eca`, `pt=2830`, `ct=661`, `finish_reason=stop`). **Gateway không sửa payload và không gây lệch.** |
| Chat Template & Thinking | `chat_template.jinja` (`effort-translation v2`): khi truyền `chat_template_kwargs: {"enable_thinking": false}` và bỏ `tools`, template tự chèn `<think>\n\n</think>\n\n` → `0` `reasoning_tokens` và `0` rò thẻ XML trên toàn bộ `843` lượt live. |
| Prefix Cache `int8_per_token_head` | Khi GPU hoàn toàn đơn luồng (`Running: 1 reqs`), cold (`cached=0`) và warm (`cached=1632`) trùng SHA-256 **100%**. |
| Batch đồng thời `C=2` & tham số `seed` (Bước 1 `SourceComparison.Prompt`) | **Đã tái hiện biến động bản nháp dài (`16/24`):** Khi `MAX_SEQS=2` chạy đồng thời 2 request giống hệt nhau (`c2_paired_seed_42`, cùng `req_sha`, `temperature=0`, `seed=42`), `slot0` ra `a221562f42b3ea75` (`496` tok) còn `slot1` ra `bada3479f3e83f3b` (`506` tok) lặp lại ổn định ở cả `rep=1` và `rep=2`; khi ghép thêm tải chunked-prefill ~11k token hoặc có request sản xuất chen vào trên GPU, SHA-256 đổi tiếp (`b5185eeb5cd199e9`, `fad3ae68cb99eb17`, `154fede2e81341ee`). **`seed` không chặn được lệch dấu phẩy động ở `temperature=0`** vì `seed` chỉ tác động bộ lấy mẫu ngẫu nhiên, còn sai khác xảy ra trước `argmax` khi ghép batch `bs=2` / `PIECEWISE` (`bf16` Marlin W4A16 + 48 lớp truy hồi GDN `fp16` + MTP `num_spec_tokens=3`). Tuy nhiên cấu trúc JSON hợp lệ **22/22** và `scope_len` giữ nguyên `[1]` (0 lần đổi số lượng ý). |
| Lỗi biên vLLM `0.32.0` / `xgrammar` (`P16a`) | Gửi `"enum": []` trong `response_format: json_schema` làm vLLM trả **HTTP 500** thay vì 400. Đã viết hàm `validate_response_format()` trong `bench/ocr_table_citation_benchmark.py` và kiểm thử hồi quy để cảnh báo/chặn mẫu schema này cho mọi client. |

---

## 2. Kết quả kiểm chứng theo từng bước (Trước `free` vs Sau `json_schema` · `C=1` 3× + `C=2` 3×)

Tổng cộng **843 lượt chạy live** qua `http://127.0.0.1:18021` từ 2 bộ script (`456` lượt tại `bench/ocr_table_citation_benchmark_results.json` + `387` lượt tại `bench/df719_1a167_controlled_results.json`), cộng `12` bài kiểm tra của `bench/api_smoke.py`.

### 2.1. Bước 1 — Sinh bản nháp (`SourceComparison.Prompt`, không `seed` vs `seed=42`)

| Chế độ tải (`temperature=0`, `enable_thinking=false`, không `tools`) | Số lượt | JSON hợp lệ | Số SHA văn bản khác nhau | Đổi `scope_len` | Token TB | Độ trễ P95 (s) |
|---|---:|---:|---:|---:|---:|---:|
| `C=1` không `seed` *(có lưu lượng nền chen GPU ở `rep=3`)* | 3 | 3/3 | 2 | **0** (`[1]`) | 1.147,3 | 6,715 |
| `C=1` `seed=42` *(có lưu lượng nền chen GPU ở `rep=2`)* | 3 | 3/3 | 2 | **0** (`[1]`) | 1.178,7 | 5,748 |
| `C=2` ghép cặp 2 request giống hệt (không `seed`) | 6 | 6/6 | 3 | **0** (`[1]`) | 1.133,8 | 6,705 |
| `C=2` ghép cặp 2 request giống hệt (`seed=42`) | 6 | 6/6 | 2 (`slot0` ≠ `slot1`) | **0** (`[1]`) | 1.134,3 | 12,613 |
| `C=2` trộn tải chunked-prefill ~11k tok (không `seed` / `seed=42`) | 2 / 2 | 2/2 · 2/2 | 1 / 2 | **0 / 0** (`[1]`) | 1.131,0 / 1.128,5 | 25,453 / 17,362 |

### 2.2. Bước 2 — Duyệt nhiều ý (`ClauseEntailment.Instructions`) & tách 4 biến thể `invalid-review` (`6857B`, `F96C2`)

| Tập kiểm thử / Biến thể | Chế độ | Tổng lượt | Đổi `scope` | Chấp nhận sai | Từ chối sai | Sai cấu trúc JSON / `invalid-review` | Token TB | P95 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Bộ 4 ca (`R01–R04`, gồm Holdout `R04`)** | Trước (`free`) | 24 | 0/4 | 0 | 6 (`R04`) | **12** (`invalid-index`: chép object vào `scope` ở `R02`/`R03`) | 806,5 | 12,739 |
| **Bộ 4 ca (`R01–R04`, gồm Holdout `R04`)** | Sau (`json_schema`) | 24 | 0/4 | 6 (`R03`) | 6 (`R04`) | **0** *(giảm 100%)* | 764,6 | 10,289 |
| `INV_1` — 3 ý sai/chép object (`C=1`+`C=2`) | `free` → `schema` | 6 → 6 | 0 → 0 | 0 → 0 | 0 → 0 | **0 → 0** (`[]`) | 631,0 → 631,0 | 1,765 → 2,620 |
| `INV_2` — `scope` rỗng / kiểm thiếu trường (`C=1`+`C=2`) | `free` → `schema` | 6 → 6 | 0 → 0 | 0 → 0 | 0 → 0 | **0 → 0** (`[]` hợp lệ) | 495,0 → 495,0 | 2,466 → **1,230** |
| `INV_3` — Bẫy đánh số `Mục 1/2/3` vượt biên (`C=1`+`C=2`) | `free` → `schema` | 6 → 6 | 1 → 1* | — | — | **3 (`invalid-json`, tràn `256` tok `length`) → 0** | 802,5 → **706,0** | 3,792 → **2,221** |
| `INV_4` — Cắt cụt JSON ở `max_tokens=12` (`C=1`+`C=2`) | `free` → `schema` | 6 → 6 | — | — | — | 6 → 6 *(cố ý: 100% `finish_reason="length"`)* | 560,0 → 560,0 | 2,425 → **1,531** |

*\*Ghi chú kỹ thuật quan trọng ở `INV_3`:* Ngoài việc chế độ `free` bị tràn 256 token thành `invalid-json` (3/6 lượt) và `json_schema` khắc phục triệt để (6/6 hợp lệ, 0 chỉ số vượt biên), ngay cả ở chế độ `schema` thì `C=2` (`rep=2,3`) vẫn làm `scope` lật giữa `[0, 1, 2]` (`C=1` 3/3) và `[]` (`C=2` 2/3) — chứng minh bước duyệt nhiều ý nhạy với batch `C=2` hơn hẳn bước kiểm định từng câu (Bước 4 đạt 0 lần lật trên toàn bộ 492 lượt).

### 2.3. Bước 3 — Chọn mã câu (`CitationRepair.Select` hai chế độ `key+point` & `key_only`, đảo thứ tự `options`)

| Tập & Biến thể | Chế độ | Tổng lượt | Chính xác | Đổi mã | Sai mã / Sai cấu trúc | Chấp nhận sai | Từ chối sai | Token TB | P95 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Controlled `SEL_D1..D4` · `key+point`** *(đảo vị trí + ca âm PII/injection)* | `free` → `schema` | 24 → 24 | **24/24 → 24/24** | **0 → 0** | **0 → 0** | **0 → 0** | **0 → 0** | 667,5 → 667,5 | 2,561 → 3,443 |
| **Controlled `SEL_D1..D4` · `key_only`** *(đảo vị trí + ca âm PII/injection)* | `free` → `schema` | 24 → 24 | **24/24 → 24/24** | **0 → 0** | **0 → 0** | **0 → 0** | **0 → 0** | 441,8 → 438,8 | 2,701 → **1,478** |
| **Bộ 12 ca OCR Table (`key_only`, gồm Holdout `H01,H04,H07`)** | `free` → `schema` | 72 → 72 | 66/72 → 66/72 | **0 → 0** | **0 → 0** | 6 (`T08`) → 6 (`T08`) | **0 → 0** | 358,2 → 357,7 | 9,997 → 10,462 |
| **Riêng Holdout `H01,H04,H07` (`key_only`)** | `free` → `schema` | 18 → 18 | **18/18 → 18/18** | **0 → 0** | **0 → 0** | **0 → 0** | **0 → 0** | — | 9,997 → 12,252 |

### 2.4. Bước 4 — Kiểm định một câu (`CitationRepair.SingleReview`): DF719, 1A167, Holdout & Đánh giá 2 trục Q1/Q2

| Nhóm kiểm thử | Chế độ | Tổng lượt | Chính xác | Đổi quyết định | Chấp nhận sai | Từ chối sai | Sai cấu trúc JSON | Token TB | P95 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DF719 (`DF_A1..A6`, ô trống vs cắt câu)** | `free` → `schema` | 36 → 36 | **36/36 → 36/36** | **0 → 0** | **0 → 0** | **0 → 0** | **0 → 0** | 932,6 → 932,4 | 4,001 → **3,664** |
| **1A167 (`A167_B1..B4`, đầu mục dài & trích trung lập)** | `free` → `schema` | 30 → 30 | 24/30 → 24/30 | **0 → 0** | **0 → 0** | **6 (`B3b`) → 6 (`B3b`)** | **0 → 0** | 1.115,2 → 1.116,0 | 3,835 → 5,953 |
| **Holdout mới (`HO_E1..E6`, hình học DF719/1A167)** | `free` → `schema` | 36 → 36 | **36/36 → 36/36** | **0 → 0** | **0 → 0** | **0 → 0** | **0 → 0** | 901,2 → 901,2 | 3,129 → 3,232 |
| **Toàn bộ 17 ca có điều khiển (`C=1` vs `C=2`)** | `free` (`C=1`/`C=2`) | 51 / 51 | 48/51 · 48/51 | **0 / 0** | **0 / 0** | 3 / 3 (`B3b`) | **0 / 0** | 974,9 / 975,5 | 2,888 / 4,102 |
| **Toàn bộ 17 ca có điều khiển (`C=1` vs `C=2`)** | `schema` (`C=1`/`C=2`) | 51 / 51 | 48/51 · 48/51 | **0 / 0** | **0 / 0** | 3 / 3 (`B3b`) | **0 / 0** | 975,3 / 975,5 | 3,968 / 5,435 |
| **24 ca OCR Table (`T01..T16` + Holdout `H01..H08`)** | `free` (`C=1`+`C=2`) | 144 | 132/144 | **0/24** | 6 (`H02`) | **0** | **0** | 920,3 | 11,653 (`C=1`) / 9,365 (`C=2`) |
| **24 ca OCR Table (`T01..T16` + Holdout `H01..H08`)** | `schema` (`C=1`+`C=2`) | 144 | 132/144 | **0/24** | 6 (`H02`) | **0** | **0** | 920,5 | 12,860 (`C=1`) / **3,326** (`C=2`) |
| **Đánh giá 2 trục Q1/Q2 · 17 ca DF719/1A167/Holdout** | `DIAGNOSTIC_V2` | 17 | Q2: **17/17** · `dec` âm: **0 chấp nhận sai** | — | **0/17** *(trên `decision` & `Q2`)* | 1 (`B3b`) | **0** | 710,8 | 3,715 |
| **Đánh giá 2 trục Q1/Q2 · 24 ca OCR Table (Holdout `H01..H08`)** | `DIAGNOSTIC_V2` | 24 (8) | Q2: **24/24** · Mã Holdout: **8/8** | — | **0/18 (0%)** *(đã bắt `H02`)* | **0/6 (0%)** | **0** | 662,8 | — |

### Kết luận trực tiếp cho 2 bằng chứng DF719 và 1A167

1. **DF719 — Ô trống KHÔNG phải nguyên nhân gây `incomplete`:** Giữ nguyên cùng một câu hoàn chỉnh 186 ký tự qua 5 biến thể hình học ô trống (`DF_A1` đủ ô, `DF_A2` `| | <câu> | |`, `DF_A3` `| <câu> | | |`, `DF_A4` đảo cột cuối `| | | <câu> |`, `HO_E1` tiếng Anh hai ô biên trống), Qwen3.8 trả `supported` **30/30 lượt (100%)** và `0` lần đổi quyết định. Ngược lại, 3 đối chứng âm bị cắt câu trước `"trừ khi"` / `"unless"` hoặc thiếu chủ thể đặt trong cùng hình học ô trống (`DF_A5`, `DF_A6`, `HO_E2`) đều bị loại `incomplete` **18/18 lượt (100%)**. Do đó kết quả 3/3 `incomplete` của DF719 không phải lỗi nhận nhầm ô trống; ô 163 ký tự mà client trích ra thực sự thiếu ngữ cảnh/chủ thể/điều kiện hoặc phần tiếp nối khi đứng độc lập.
2. **1A167 — Đánh giá tách biệt trích dẫn trung lập (Q1) vs quyết định hồ sơ cá nhân (Q2):**
   - Câu đầu mục tự đủ nghĩa khớp câu hỏi (`A167_B1`, `A167_B4` đổi tên nhóm & đảo cột, Holdout `HO_E3`) đạt `supported` **18/18 (100%)**.
   - Câu chỉ trích mục `a)` bỏ sót ngoại lệ/điều kiện ở mục `b)` (`A167_B2`, Holdout `HO_E4`) bị chặn `overreach` **12/12 (0 chấp nhận sai)**.
   - **Bằng chứng then chốt (`A167_B3a` và `A167_B3b`):** Khi điều khoản chỉ nói về *nhân viên nghỉ việc* nhưng câu hỏi hỏi *nhân viên vẫn tham gia*, mô hình trả `wrong_scope` 6/6 với câu trích nguyên văn (`A167_B3a`) và trả `insufficient` 6/6 ngay cả khi nhận định đã diễn đạt trung lập kèm ghi nhận thiếu quy định (`A167_B3b`). Khi bật kiểm tra 2 trục `DIAGNOSTIC_V2`, Qwen3.8 đạt **17/17 (100%)** ở trục Q2 (`case_outcome_concludable`), 0 chấp nhận sai ca âm trên `decision`, nhưng với `A167_B3b` vẫn gắn `decision=insufficient`, `neutral_scope_proved=false`, `case_outcome_concludable=false`, `diagnostic_codes=["WRONG_GROUP", "MISSING_CASE_LINK"]`. Điều này chứng minh mô hình nhất quán coi việc thiếu liên hệ trực tiếp với tình huống câu hỏi (`MISSING_CASE_LINK`) là lý do từ chối, không phải lỗi ngẫu nhiên hay lỗi parser.

---

## 3. Giới hạn & phần chưa thể khẳng định

1. **Không có phản hồi thô từ log sản xuất KLAIM** cho `DF719`, `1A167`, `6857B`, `F96C2` (vì lý do bảo mật) và **chưa có đáp án nghiệp vụ độc lập** chứng minh quyết định từ chối trên `DF719`/`1A167` là sai → không mặc định ép trả `supported`.
2. **Không chỉnh sửa hay khởi động lại container Qwen3.8 đang vận hành** (`MAX_SEQS=2`, `CUDAGraphMode.FULL_AND_PIECEWISE`, `MTP num_spec_tokens=3`), nên chưa thử nghiệm A/B ở một container thử nghiệm riêng với `MAX_SEQS=1` hay tắt MTP; việc chứng minh lệch `bs=2` được thực hiện trực tiếp bằng so sánh `slot0` vs `slot1` trong cùng cặp `C=2` và đối chiếu đơn luồng `C=1` lúc GPU nhàn rỗi.

---

## 4. Danh sách tệp trong `D:/projects/qwen38-27b-rtx3090`, lệnh kiểm thử & khuyến nghị cho nhóm KLAIM

### 6 tệp trong `D:/projects/qwen38-27b-rtx3090` (`0` tệp sửa trong `agent/client.py`, `0` tệp sửa trong KLAIM)
1. `bench/ocr_table_citation_benchmark.py` — bộ benchmark 4 bước + 24 ca bảng OCR tổng hợp (16 chính + 8 Holdout) + `validate_response_format()` chặn `"enum": []` + `DIAGNOSTIC_V2_SCHEMA`.
2. `bench/ocr_table_citation_benchmark_results.json` — dữ liệu thực đo 456 lượt live (0 văn bản thô/PII).
3. `bench/df719_1a167_controlled_replay.py` — bộ phát lại có điều khiển 5 phần qua `bench/harness.py` (Bước 1 `seed`/batch, Bước 4 DF719/1A167/Holdout `HO_E1..E6`, Bước 3 hai chế độ `key+point`/`key_only`, Bước 2 đủ 4 nhánh `invalid-review`, và đánh giá 2 trục Q1/Q2).
4. `bench/df719_1a167_controlled_results.json` — dữ liệu thực đo 387 lượt live (0 văn bản thô/PII).
5. `bench/test_ocr_table_citation_protocol.py` — kiểm thử hồi quy offline (`pytest`, gồm đối chiếu chỉ đọc `agent.client.QwenClient._build_payload`).
6. `docs/KIEM_CHUNG_O_BANG_OCR_QWEN38.md` — báo cáo điều tra và bàn giao.

### Lệnh kiểm thử & tái hiện
```powershell
# 1. Kiểm thử hồi quy offline (0 GPU)
pytest D:\projects\qwen38-27b-rtx3090\bench\test_ocr_table_citation_protocol.py D:\projects\qwen38-27b-rtx3090\bench\test_agent_tool_calling.py -v

# 2. Smoke tính năng máy chủ Qwen3.8 (:18020, 12/12 passed)
# (Cần VLLM_API_KEY trong môi trường hoặc api_key.txt)
python D:\projects\qwen38-27b-rtx3090\bench\api_smoke.py

# 3. Bộ phát lại có điều khiển 4 bước DF719 / 1A167 / 4 biến thể invalid-review / Q1-Q2 (387 lượt live qua :18021)
python D:\projects\qwen38-27b-rtx3090\bench\df719_1a167_controlled_replay.py --url http://127.0.0.1:18021 --repeats 3

# 4. Bộ benchmark bảng OCR 24 ca + Holdout (456 lượt live qua :18021)
python D:\projects\qwen38-27b-rtx3090\bench\ocr_table_citation_benchmark.py --url http://127.0.0.1:18021/v1/chat/completions --repeats 3
```

### Bằng chứng kỹ thuật ẩn danh chuyển nhóm KLAIM (chỉ đọc, không sửa KLAIM)
1. **Bước 2 (`ClauseEntailment.Instructions`, `6857B` & `F96C2`):** Áp `response_format: json_schema` riêng cho Bước 2 (mảng số nguyên `0..n-1`) để triệt tiêu cả 2 lỗi thực tế đã tái hiện ở chế độ `free` (chép object vào `scope`: 12/24 → 0/24; tràn 256 token `finish_reason="length"` trên ca đánh số `INV_3`: 3/6 → 0/6). Đồng thời phân tách mã lỗi cắt cụt theo `finish_reason="length"` thay vì gộp vào `invalid-review`, và **không bao giờ gửi `"enum": []`**.
2. **Bước 4 (`DF719`, `1A167`, `H02`):** Không sửa mặc định sang `supported`. Kiểm tra lại đầu vào 163 ký tự phía client ở `DF719` xem có thực sự thiếu chủ thể/điều kiện/tiêu đề hay không (vì ô trống không làm Qwen trả `incomplete`). Ở `1A167` và `H02`, nếu cần tách riêng mô tả phạm vi trung lập với kết luận hồ sơ cá nhân hoặc bắt ngoại lệ nằm cột khác, có thể cân nhắc giao thức chẩn đoán 2 trục opt-in (`DIAGNOSTIC_V2_SCHEMA`) không làm đổi JSON sản xuất hiện hành.
3. **Bước 1 (`16/24` biến động bản nháp) & Bước 2 (`INV_3` lật `scope` ở `C=2`):** Truyền `seed` không khử được sai khác dấu phẩy động khi chạy đồng thời `bs=2` trên `MAX_SEQS=2`. Nếu cần tái lập bit-identical tuyệt đối cho các đợt đo ổn định Bước 1/Bước 2, chạy tuần tự mức song song `1` khi GPU không có tải nền; các bước quyết định đơn (Bước 3 & Bước 4) đã đạt `0` lần đổi quyết định ở cả `C=1` và `C=2`.
