# Qwen3.8-27B trên RTX 3090 với vLLM và DFlash2

## Phân tích kỹ thuật và đề xuất áp dụng cho KLAIM / Hermes Mini

**Ngày cập nhật:** 26/08/2026  
**Phạm vi:** Qwen3.8-27B, RTX 3090, vLLM, DFlash2, xử lý tài liệu bảo hiểm và AI agent offline

---

## 1. Tóm tắt điều hành

Repo `syv-ai/qwen38-27b-rtx3090` là một phương án rất đáng thử để vận hành Qwen3.8-27B trên một RTX 3090 24 GB, đặc biệt cho Hermes Mini, coding agent và các tác vụ xử lý tài liệu bảo hiểm.

Tuy nhiên, đây không phải bản cài vLLM tiêu chuẩn. Repo sử dụng lượng tử hóa, nhiều bản vá vLLM, speculative decoding, DFlash2, prefix cache và các cơ chế nén cache. Vì vậy, chưa nên đưa thẳng vào production nếu chưa kiểm thử độ chính xác, độ ổn định, khả năng xử lý hình ảnh và tải đồng thời.

Kết luận chính:

- Qwen3.8-27B phù hợp để chạy local/offline trên RTX 3090 khi được lượng tử hóa và tối ưu đúng cách.
- Tốc độ thực tế cho một người dùng khoảng 100–130 token/giây trong điều kiện phù hợp; con số hơn 1.000 token/giây là tổng throughput khi chạy nhiều yêu cầu đồng thời.
- DFlash2 hữu ích nhất với một người dùng, coding agent, chỉnh sửa và tái tạo nội dung đã có trong prompt.
- Prefix cache có thể đem lại lợi ích lớn hơn việc tăng context tối đa.
- Với KLAIM, AI chỉ nên trích xuất, phân tích và đề xuất; công thức phí và quyết định nghiệp vụ chính thức phải được thực hiện bởi code/rule engine.
- Nên tách endpoint phục vụ agent cá nhân và endpoint batch phục vụ nhiều người dùng.

---

## 2. Các nguồn được phân tích

| Nguồn | Vai trò |
|---|---|
| [Qwen3.8-27B chính thức](https://huggingface.co/Qwen/Qwen3.8-27B) | Mô hình gốc 27B, đa phương thức, context native 262K |
| [Repo tối ưu RTX 3090](https://github.com/syv-ai/qwen38-27b-rtx3090) | Lượng tử hóa, vá vLLM, speculative decoding và quản lý cache cho GPU 24 GB |
| [DFlash2](https://inco.ai/blog/dflash2/) | Bộ dự đoán song song nhiều token nhằm tăng tốc quá trình sinh |
| [NVIDIA Ampere GA102 Whitepaper](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf) | Nền tảng phần cứng của RTX 3090 và khả năng tăng tốc Tensor Core |

Mối quan hệ giữa các thành phần:

```mermaid
flowchart TD
    A["Qwen3.8-27B gốc"] --> B["Lượng tử hóa trọng số"]
    B --> C["Kernel INT8/INT4 trên RTX 3090"]
    C --> D["MTP hoặc DFlash2 dự đoán trước"]
    D --> E["Qwen kiểm tra nhiều token mỗi lượt"]
    E --> F["OpenAI-compatible API"]
```

---

## 3. Kiến trúc Qwen3.8-27B

Theo model card chính thức, Qwen3.8-27B có các đặc điểm:

- 27 tỷ tham số.
- 64 lớp.
- Hidden dimension 5.120.
- Cấu trúc lai giữa Gated DeltaNet và attention.
- Hidden layout: `16 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))`.
- 48 linear-attention head cho V và 16 head cho QK trong DeltaNet.
- 24 Q-head và 4 KV-head trong attention.
- Được huấn luyện sẵn với Multi-Token Prediction — MTP.
- Hỗ trợ hình ảnh và video thông qua vision encoder.
- Thinking mode có thể bật/tắt và điều chỉnh mức suy luận.
- Context native 262.144 token.
- Có thể mở rộng về mặt kiến trúc đến 1.000.000 token bằng YaRN.

### 3.1. Vì sao kiến trúc này thuận lợi cho GPU 24 GB?

Qwen3.8-27B không sử dụng full attention ở toàn bộ 64 lớp. Phần lớn các khối dùng DeltaNet và chỉ một phần dùng attention. Đồng thời, GQA chỉ sử dụng 4 KV-head.

Điều này giúp giảm áp lực KV cache so với một Transformer dense 27B sử dụng full attention ở mọi lớp. Vì vậy, sau khi lượng tử hóa, mô hình có khả năng chạy context dài hơn trên GPU 24 GB.

### 3.2. Không nên hiểu sai context 1 triệu token

Context 1 triệu token là khả năng mở rộng của kiến trúc và cấu hình YaRN, không có nghĩa RTX 3090 có thể vận hành một triệu token với độ trễ phù hợp.

Trong thực tế:

- 64K phù hợp cho chat và agent thông thường.
- Khoảng 138K–150K phù hợp cho tài liệu dài khi chấp nhận độ trễ lớn hơn.
- Khoảng 240K–262K chỉ nên dùng cho workload đặc biệt và phải kiểm thử kỹ.
- Context càng dài thì thời gian prefill và thời gian đến token đầu tiên càng tăng.

---

## 4. Nền tảng phần cứng RTX 3090

Theo NVIDIA, RTX 3090 sử dụng GPU GA102 với:

| Thông số | Giá trị |
|---|---:|
| Bộ nhớ | 24 GB GDDR6X |
| Băng thông bộ nhớ cực đại | 936 GB/giây |
| Streaming Multiprocessor | 82 SM |
| CUDA core | 10.496 |
| Tốc độ bộ nhớ | 19,5 Gbps |
| Tổng công suất thiết kế | 350 W |

Tensor Core thế hệ thứ ba của GA10x hỗ trợ FP16, BF16, TF32, INT8 và INT4. Đây là cơ sở phần cứng để repo tận dụng các phép nhân ma trận INT8/INT4.

Trong suy luận LLM, tốc độ không chỉ phụ thuộc số CUDA core. Các yếu tố quan trọng còn gồm:

- Băng thông bộ nhớ.
- Định dạng và dung lượng trọng số.
- Kernel GEMM có sử dụng Tensor Core hay không.
- Dung lượng KV/recurrent-state cache.
- Chi phí prefill và verify attention.
- Mức độ đồng thời của các request.

---

## 5. Các kỹ thuật tối ưu của repo

Repo không chỉ chạy Qwen bằng lệnh vLLM mặc định. Nó kết hợp:

- Trọng số INT8 để sử dụng Tensor Core.
- Trạng thái DeltaNet FP16.
- `lm_head` và drafter INT4 đã hiệu chuẩn.
- Split-KV verify attention.
- MTP speculative decoding.
- DFlash2 tùy chọn.
- Prefix cache cho tài liệu hoặc codebase được sử dụng lại.
- KVarN KV cache 4/2-bit cho context rất dài.
- Các bản vá riêng cho vLLM V2 runner, allocator và CUDA graph.

Điều này đem lại hiệu năng cao nhưng đồng thời làm tăng yêu cầu kiểm soát phiên bản và kiểm thử hồi quy.

---

## 6. Diễn giải benchmark đúng cách

Các con số dưới đây là số liệu do repo công bố trên RTX 3090, thường giới hạn công suất ở 250 W. Chúng cần được kiểm chứng lại trên máy thực tế.

| Trường hợp | Tốc độ tham khảo |
|---|---:|
| Một người dùng, MTP | khoảng 118–126 tok/s |
| Một người dùng, DFlash2 | khoảng 127–137 tok/s |
| Tái tạo/chỉnh sửa tài liệu có nội dung nằm trong prompt | có thể khoảng 260–382 tok/s |
| 64 yêu cầu đồng thời ở batch mode | khoảng 1.000 tok/s tổng |
| Prefill prompt 100K token | khoảng 1.000 tok/s, gần 100 giây |

### 6.1. Con số 1.000 tok/s có nghĩa gì?

Đây là tổng throughput của nhiều request được batch, không phải một người dùng nhận câu trả lời với tốc độ 1.000 tok/s.

Đối với Hermes Mini chạy một agent, kỳ vọng hợp lý hơn là:

- Khoảng 100–130 tok/s khi context ngắn hoặc trung bình.
- Khoảng 40–80 tok/s ở nhiều tác vụ context dài.
- Tốc độ giảm khi context tăng lên 50K–200K.
- TTFT trở thành điểm nghẽn khi đưa cả hợp đồng, hồ sơ hoặc codebase lớn vào prompt.

### 6.2. Không so sánh benchmark khác harness một cách trực tiếp

Tốc độ phụ thuộc:

- Độ dài input.
- Độ dài output.
- Greedy hay sampling.
- Thinking bật hay tắt.
- Số request đồng thời.
- Context cache đã nóng hay chưa.
- Giới hạn công suất GPU.
- Bare metal, Docker, WSL2 hay VM passthrough.

Do đó, cần sử dụng cùng một bộ prompt và cùng cấu hình để so sánh MTP, DFlash2 và batch mode.

---

## 7. DFlash2 hoạt động như thế nào?

Sinh token thông thường diễn ra tuần tự:

```text
token 1 → token 2 → token 3 → token 4
```

DFlash2 tạo một khối candidate song song, sau đó mô hình Qwen chính kiểm tra cả khối. Nếu nhiều candidate được chấp nhận, số lần chạy mô hình chính giảm.

DFlash2 bổ sung:

- Bộ chọn đường đi giữa các candidate.
- Biểu diễn nhỏ cho quan hệ giữa các cặp token.
- Dynamic convolution hai vị trí để truyền thông tin cục bộ trong block.
- Rejection sampling để khôi phục phân phối chính xác của mô hình đích.

Trong thử nghiệm của Inco trên Qwen3.5-4B, DFlash2 đạt acceptance length trung bình 5,97 token so với 4,54 của MTP. Phần bổ sung làm tăng khoảng 1,3% độ trễ chu kỳ draft–verify trong thử nghiệm được công bố.

### 7.1. Lợi ích thực tế trên RTX 3090

Trong repo:

- DFlash2 đề xuất 7 token trong một lượt.
- MTP mặc định đề xuất 4 token theo chuỗi.
- Chat thông thường thường tăng khoảng 8–15%, không phải tăng nhiều lần.
- Tăng tốc nổi bật khi output phải sao chép, trích dẫn hoặc chỉnh sửa nội dung đã có trong prompt.

### 7.2. Tác vụ phù hợp với DFlash2

- Coding agent làm việc trên cùng codebase.
- Trích dữ liệu từ hợp đồng.
- Chuẩn hóa điều khoản.
- Chỉnh sửa văn bản theo tài liệu nguồn.
- Tạo phụ lục hoặc sửa đổi bổ sung.
- Sinh báo cáo bám sát hồ sơ gốc.
- Hỏi đáp nhiều lượt trên cùng tài liệu.

### 7.3. Hạn chế

- DFlash2 sử dụng nhiều recurrent-state memory hơn MTP.
- Hiệu quả tốt nhất ở một hoặc ít stream.
- Khi số người dùng tăng, tốc độ trên từng người giảm mạnh.
- Verify block dài làm giảm số request có thể cùng resident trên GPU.

---

## 8. Prefix cache là tối ưu quan trọng nhất cho tài liệu

Theo benchmark của repo, ở lượt hỏi thứ hai trên tài liệu khoảng 25K token:

- Không cache: khoảng 22,4 giây đến token đầu tiên.
- Có prefix cache: khoảng 0,56 giây.

Với tài liệu khoảng 100K token trong profile tương ứng:

- Cold request: khoảng 169 giây.
- Lượt tiếp theo dùng cache: khoảng 4,7 giây.

Các số liệu cụ thể có thể thay đổi theo phần cứng và phiên bản, nhưng bản chất tối ưu là rất quan trọng: tránh prefill lại phần tài liệu không đổi.

### 8.1. Thiết kế prompt/cache cho KLAIM

1. Chuẩn hóa hợp đồng thành một prefix ổn định.
2. Cache theo `document_version_id` hoặc `policy_version_id`.
3. Không thay đổi thứ tự phần tài liệu nền giữa các lượt hỏi.
4. Đặt câu hỏi mới và tool result ở cuối prompt.
5. Tạo cache mới khi hợp đồng có phiên bản hoặc sửa đổi bổ sung mới.
6. Không nối toàn bộ lịch sử hội thoại nếu làm thay đổi prefix một cách không cần thiết.
7. Theo dõi tỷ lệ cache hit và thời gian TTFT.

---

## 9. Cấu hình đề xuất

### 9.1. Hermes Mini cá nhân hoặc một cán bộ nghiệp vụ

```env
SPEC=dflash2
PREFIX_CACHE=1
CTX=long
```

Phù hợp với:

- Một đến hai người dùng chính.
- Hội thoại dài trên cùng tài liệu.
- Đọc một hợp đồng rồi hỏi nhiều câu.
- Coding agent làm việc trên cùng codebase.

Không nên bật ngay `DFLASH_TOKENS=15` cho chat thông thường vì lợi ích nhỏ nhưng chiếm nhiều recurrent-state memory.

### 9.2. Worker tạo hoặc chỉnh sửa văn bản theo tài liệu nguồn

```env
SPEC=dflash2
PREFIX_CACHE=1
DFLASH_TOKENS=15
```

Phù hợp với:

- Trích xuất nguyên văn.
- Tạo phụ lục từ hợp đồng.
- Áp dụng chỉnh sửa vào tài liệu.
- Chuẩn hóa báo cáo theo mẫu.
- Sinh nội dung phải bám sát hồ sơ gốc.

Worker này nên được quản lý bằng queue và không phục vụ nhiều người đồng thời.

### 9.3. KLAIM phục vụ nhiều cán bộ

```env
SPEC=mtp
PREFIX_CACHE=1
```

Hoặc sử dụng profile batch của repo.

MTP hoặc batch mode phù hợp hơn khi:

- Có nhiều người dùng đồng thời.
- Các yêu cầu độc lập.
- Cần tổng throughput cao.
- Job được đưa vào hàng đợi.

### 9.4. Tách endpoint theo workload

| Endpoint | Cấu hình | Mục đích |
|---|---|---|
| `/v1/agent-fast` | DFlash2, 64K–138K | Hermes cá nhân, coding, xử lý tài liệu tương tác |
| `/v1/document-edit` | DFlash2, verify block dài, queue | Trích dẫn, tạo/chỉnh sửa tài liệu |
| `/v1/batch` | MTP hoặc batch, 64K–150K | KLAIM, nhiều người dùng, job nghiệp vụ |

---

## 10. Kiến trúc áp dụng cho KLAIM và Hermes Mini

```mermaid
flowchart TD
    U["Cán bộ nghiệp vụ"] --> K["KLAIM API"]
    K --> W["Workflow và hàng đợi"]
    W --> R["Router workload AI"]
    R --> A["Agent Fast - DFlash2"]
    R --> D["Document Edit - DFlash2"]
    R --> B["Batch - MTP"]
    A --> Q["Qwen3.8-27B trên RTX 3090"]
    D --> Q
    B --> Q
    K --> E["Rule Engine và dữ liệu chính thức"]
```

### 10.1. Phân định trách nhiệm

| Thành phần | Trách nhiệm |
|---|---|
| KLAIM | Workflow, phân quyền, dữ liệu chính thức, audit và trạng thái nghiệp vụ |
| Hermes Mini | Lập kế hoạch tác vụ, gọi tool, tổng hợp và trình bày kết quả AI |
| Qwen3.8-27B | Hiểu tài liệu, trích xuất, phân tích, tạo dự thảo |
| Rule Engine | Tính phí, kiểm tra quyền lợi, điều kiện và giới hạn trách nhiệm |
| Human Review | Phê duyệt kết quả có ảnh hưởng nghiệp vụ |

Nguyên tắc: **KLAIM quản lý workflow nghiệp vụ; Hermes chỉ thực hiện tác vụ AI và trả kết quả.**

---

## 11. Áp dụng cho tài liệu bảo hiểm

### 11.1. Các tác vụ AI nên thực hiện

- Nhận diện loại hợp đồng và tài liệu.
- Trích xuất bên mua, người được bảo hiểm và thời hạn bảo hiểm.
- Trích bảng quyền lợi, hạn mức, điều kiện và loại trừ.
- So sánh phiên bản hợp đồng.
- Phát hiện điểm thay đổi giữa hợp đồng và sửa đổi bổ sung.
- Sinh dự thảo phụ lục.
- Tạo bảng mapping từ văn bản sang tham số rule engine.
- Tạo câu trả lời có trích dẫn vị trí nguồn.

### 11.2. Các tác vụ không giao hoàn toàn cho LLM

- Tính phí chính thức.
- Áp dụng thuế và quy tắc làm tròn.
- Quyết định quyền lợi chi trả.
- Phê duyệt bồi thường.
- Thay đổi dữ liệu hợp đồng chính thức.
- Ký hoặc phát hành sửa đổi bổ sung.

Các tác vụ này phải chạy qua code, rule engine, validation và phê duyệt của con người.

---

## 12. Rủi ro kỹ thuật

Repo phát triển nhanh và sử dụng nhiều bản vá. README ghi nhận một số lớp rủi ro:

- CUDA graph từng làm hỏng output ở một số độ dài prompt.
- Có thể xuất hiện câu trả lời rỗng, sai ngôn ngữ hoặc không liên quan khi gặp lỗi kernel/capture.
- KVarN 4/2-bit KV cache là lossy.
- DFlash2 sử dụng nhiều recurrent-state memory và làm giảm concurrency.
- WSL2 cần cấu hình pinned memory riêng.
- Một số bản vá được backport từ pull request vLLM chưa ổn định.
- Benchmark chủ yếu được đo bởi tác giả repo trên một RTX 3090.

### 12.1. Khuyến nghị kiểm soát

- Pin commit của repo, image Docker, driver và CUDA version.
- Không tự động cập nhật nhánh `main` trong production.
- Chạy regression test trước mỗi lần nâng cấp.
- Kiểm tra output theo nội dung, không chỉ kiểm tra HTTP 200.
- Giữ bản triển khai ổn định có thể rollback.
- Không sử dụng `CTX=huge` cho bước tính phí hoặc quyết định chính thức.
- Ghi log cấu hình model, sampling, context length và cache mode cho mỗi request.

---

## 13. Vision và vấn đề Ampere

NVIDIA whitepaper xác nhận GA102 hỗ trợ FP16, BF16, TF32, INT8 và INT4. Tuy nhiên, tài liệu không xác nhận một lỗi cuBLAS cụ thể khiến vision crash trên Ampere.

Do đó:

- `GGML_CUDA_CUBLAS_COMPUTE_TYPE=fp32` nên được xem là workaround thuộc hệ llama.cpp/GGML nếu đã được kiểm chứng trên máy thực tế.
- Repo đang phân tích sử dụng vLLM/PyTorch và các CUDA kernel khác.
- Không nên tự động đưa biến môi trường của llama.cpp vào container vLLM.
- Cần benchmark vision độc lập trên ảnh 1080p, PDF scan, bảng quyền lợi và biểu mẫu tiếng Việt.

---

## 14. Kế hoạch kiểm thử trước production

### 14.1. Bộ dữ liệu

- 10 hợp đồng bảo hiểm từ 20–40 trang.
- 10 hợp đồng từ 50–100 trang.
- 10 bộ hợp đồng có sửa đổi bổ sung.
- PDF text, PDF scan và ảnh chụp.
- Bảng quyền lợi phức tạp.
- Tài liệu có tiếng Việt, tiếng Anh và song ngữ.
- Bộ prompt coding/Hermes Mini đại diện.

### 14.2. Ma trận cấu hình

| Biến | Giá trị cần thử |
|---|---|
| Speculation | Không speculation, MTP, DFlash2 |
| Context | 16K, 32K, 64K, 128K, 200K |
| Cache | Cold, prefix cache hit |
| Concurrency | 1, 2, 4, 8 người dùng |
| Sampling | Greedy, cấu hình mặc định, thinking on/off |
| Workload | Chat, extraction, QA, edit, quote, coding |

### 14.3. Chỉ tiêu đo

- TTFT — thời gian đến token đầu tiên.
- Token/giây trên mỗi request.
- Tổng throughput.
- VRAM cực đại.
- Số lần OOM hoặc preemption.
- Prefix-cache hit rate.
- Độ chính xác trích xuất trường dữ liệu.
- Độ đúng của citation.
- Tỷ lệ hallucination.
- Tỷ lệ tái tạo đúng văn bản nguồn.
- Độ ổn định khi chạy liên tục 8–24 giờ.

### 14.4. Điều kiện đạt đề xuất

- Không có output corruption trong regression suite.
- Không OOM ở cấu hình tải mục tiêu.
- Citation trỏ đúng nguồn.
- Kết quả tính phí từ rule engine khớp 100% với bộ mẫu chuẩn.
- AI không được tự ghi dữ liệu chính thức khi chưa có phê duyệt.
- Có thể rollback image và model configuration.

---

## 15. Đánh giá khả năng áp dụng

| Tiêu chí | Đánh giá |
|---|---|
| Hermes Mini cá nhân trên RTX 3090 | Rất phù hợp |
| Coding agent local | Rất phù hợp |
| Đọc hợp đồng 30–100 trang | Phù hợp, nên dùng prefix cache |
| Trích xuất/chỉnh sửa tài liệu | Đặc biệt phù hợp với DFlash2 |
| 30 người dùng trực tiếp đồng thời | Không phù hợp với một endpoint DFlash2 |
| Batch job nghiệp vụ | Phù hợp với batch mode và queue |
| Rule engine tính phí chính thức | Không dùng LLM thay thế |
| Đưa ngay vào production | Chưa nên; cần pin phiên bản và kiểm thử |
| Context 1 triệu trên RTX 3090 | Không thực tế cho vận hành hằng ngày |

---

## 16. Phương án triển khai đề xuất

### Giai đoạn 1 — Proof of Concept

- Cài repo bằng Docker trên RTX 3090.
- Chạy profile single-user mặc định.
- Benchmark MTP và DFlash2 trên cùng bộ prompt.
- Kiểm tra 10–20 hợp đồng thực tế đã ẩn danh.
- Đo TTFT, tok/s, VRAM và độ chính xác.

### Giai đoạn 2 — Tích hợp Hermes Mini

- Cung cấp OpenAI-compatible endpoint nội bộ.
- Hermes gọi endpoint qua model gateway.
- Bật prefix cache theo codebase/tài liệu.
- Ghi log tool call và citation.
- Bắt buộc human review ở các tác vụ nghiệp vụ.

### Giai đoạn 3 — Tích hợp KLAIM

- Thêm AI workload router.
- Tách agent, document-edit và batch queue.
- Kết nối rule engine thay vì để LLM tự tính phí.
- Quản lý phiên bản hợp đồng và cache key.
- Đưa kết quả AI vào vùng dự thảo, không ghi thẳng dữ liệu chính thức.

### Giai đoạn 4 — Vận hành ổn định

- Pin toàn bộ dependency.
- Thiết lập monitoring GPU, queue và API latency.
- Chạy kiểm thử hồi quy khi cập nhật model/repo.
- Chuẩn bị image rollback.
- Cân nhắc đưa workload dài hoặc nhiều phiên sang DGX Spark.

---

## 17. Kết luận

Phương án tối ưu cho hệ thống là:

- Dùng RTX 3090 làm node Qwen3.8-27B cho agent, coding và xử lý tài liệu.
- Sử dụng DFlash2 cho một người dùng hoặc tác vụ chỉnh sửa/trích dẫn tài liệu.
- Sử dụng MTP/batch cho nhiều người dùng và job queue.
- Tận dụng prefix cache theo phiên bản hợp đồng.
- Dùng DGX Spark cho workload dài hoặc có nhiều phiên đồng thời hơn.
- KLAIM giữ dữ liệu, workflow và rule engine chính thức.
- Hermes Mini gọi Qwen qua OpenAI-compatible API và trả kết quả AI có bằng chứng.
- Mọi quyết định nghiệp vụ quan trọng tiếp tục có code validation và human approval.

Repo có tiềm năng biến RTX 3090 thành một node inference local rất mạnh, nhưng giá trị production chỉ đạt được khi đi kèm bộ đánh giá, quản lý phiên bản và kiến trúc phân luồng workload phù hợp.

---

## 18. Tài liệu tham khảo

1. syv-ai, **Qwen3.8-27B on one RTX 3090**: <https://github.com/syv-ai/qwen38-27b-rtx3090>
2. Qwen, **Qwen3.8-27B Model Card**: <https://huggingface.co/Qwen/Qwen3.8-27B>
3. Inco AI, **DFlash 2: Keep Drafting Parallel**: <https://inco.ai/blog/dflash2/>
4. NVIDIA, **NVIDIA Ampere GA102 GPU Architecture Whitepaper v2.1**: <https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf>

> Lưu ý: Các benchmark trong tài liệu là số liệu được công bố bởi nguồn tham khảo. Trước khi áp dụng production, cần đo lại trên đúng RTX 3090, driver, CUDA, Docker image, model quantization và workload của hệ thống.
