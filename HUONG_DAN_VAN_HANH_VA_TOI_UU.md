# HƯỚNG DẪN CÀI ĐẶT, CẤU HÌNH TỐI ƯU VÀ VẬN HÀNH QWEN3.8-27B TRÊN RTX 3090

Tài liệu này hướng dẫn chi tiết cách triển khai, cấu hình các kỹ thuật tối ưu hóa hiệu năng cao nhất và tích hợp mô hình **Qwen3.8-27B** trên duy nhất **1 GPU NVIDIA RTX 3090 (24GB VRAM)** dựa trên giải pháp của `syv-ai/qwen38-27b-rtx3090`.

---

## 1. TỔNG QUAN KIẾN TRÚC & CÁC ĐỘT PHÁ TỐI ƯU

Mô hình Qwen3.8-27B là mô hình lai (Hybrid Architecture) gồm **48 layer Gated DeltaNet (GDN)** và **16 layer Attention**. Dự án tích hợp **9 cải tiến kỹ thuật chuyên sâu** giúp mô hình 27B chạy mượt mà trên 24GB VRAM:

```
                           ┌──────────────────────────────────────────────┐
                           │       Qwen3.8-27B on RTX 3090 (24GB)        │
                           └──────────────────────┬───────────────────────┘
                                                  │
                 ┌────────────────────────────────┴────────────────────────────────┐
                 ▼                                                                 ▼
      [ Single-User Profile ]                                            [ Batch Profile ]
  (Độ trễ thấp, Chat, Agent, Coding)                                (Thông lượng cao, Pipeline, Data)
  • Drafter: DFlash2 (W4A16, 5 layers)                             • int8 Tensor Cores (MLP GEMM)
  • Lookup-Drafting từ Prompt Context                              • Concurrency: lên tới 64 requests
  • Tốc độ sinh: 120 - 133 tok/s                                   • Thông lượng: 1.035 - 1.222 tok/s
  • Tốc độ trích xuất Context: 381 tok/s                           • TTFT: Phân bổ hàng đợi tối ưu
  • Hybrid Prefix Caching (1s cho turn 2)                          • Tái sử dụng System Prompt (17s vs 222s)
```

### 9 Cải tiến cốt lõi:

1. **Lượng tử hóa ma trận Embedding:** Requantize `lm_head` và `embed_tokens` sang `int8 group-128`, tiết kiệm **2.6 GB VRAM**.
2. **Patch vLLM Dequant Embedding:** Kích hoạt kernel giải lượng tử hóa trực tiếp trên GPU.
3. **Trạng thái hồi quy 16-bit (`fp16` GDN state):** Giảm 50% bộ nhớ state per-request, mở khóa đủ 64 request đồng thời.
4. **int8 Tensor Cores cho MLP GEMM:** Tăng tốc độ tính toán ma trận với độ trễ thấp.
5. **DFlash2 Block Drafter + Draft Vocab 40k:** Dự đoán trước 7 token trong 1 bước, độ bao phủ từ vựng đạt **97.5%**.
6. **Split-KV Triton Attention & Fast Sampler:** Tối ưu bước Verify đa truy vấn, tận dụng 100% SMs của RTX 3090.
7. **Patch an toàn bộ nhớ GDN:** Ngăn ngừa lỗi tràn bộ nhớ khi chạy suy đoán song song.
8. **Lookup-Augmented Drafting (`LOOKUP=1`):** Trích xuất token trực tiếp từ prompt history, đẩy tốc độ copy/quote lên **381 tok/s**.
9. **Hybrid Prefix Caching (`PREFIX_CACHE=1`):** Tái sử dụng KV cache và GDN state, tăng tốc 20× cho các lượt chat tiếp theo.

---

## 2. YÊU CẦU HỆ THỐNG (PREREQUISITES)

* **Phần cứng:**
  * GPU: NVIDIA GeForce RTX 3090 (hoặc RTX 4090 / A5000 / A10 có 24GB VRAM).
  * RAM hệ thống: Tối thiểu 32 GB.
  * Ổ cứng: Trống tối thiểu 40 GB SSD để lưu image Docker và weights model (~20 GB).
* **Phần mềm:**
  * NVIDIA Driver: Phiên bản ≥ 580 (hỗ trợ CUDA 13).
  * Docker Desktop (Windows / WSL2) có bật **NVIDIA Container Toolkit**.

---

## 3. QUY TRÌNH CÀI ĐẶT & KHỞI CHẠY (SETUP)

### Bước 1: Clone Repository

```powershell
cd D:\projects
git clone https://github.com/syv-ai/qwen38-27b-rtx3090.git
cd qwen38-27b-rtx3090
```

### Bước 2: Tạo file cấu hình môi trường `.env`

Tạo file `.env` tại thư mục gốc `D:\projects\qwen38-27b-rtx3090\.env` với nội dung tối ưu:

```env
PORT=18020
MODELS_DIR=./models
VLLM_API_KEY=trolyao-qwen38-secret-key
VERIFY=0

# Cấu hình Single-User Tối ưu Độ trễ (DFlash2 + Context Lookup + Cache)
SPEC=dflash2
DFLASH_TOKENS=7
PREFIX_CACHE=1
CTX=fast

# Tối ưu bộ nhớ & Chống crash/trôi RAM trên Windows Desktop RTX 3090 (24GB VRAM)
KV_MEM=3000000000
GPU_UTIL=0.85
DFLASH_MAX_LEN=24576
MAX_LEN=24576
MAX_SEQS=2

# Bật CUDA Graph tĩnh (TUYỆT ĐỐI KHÔNG DÙNG --enforce-eager)
EXTRA_ARGS=

# WSL2: Allocator & Pinned Memory
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
VLLM_WSL2_ENABLE_PIN_MEMORY=1
```

> ⚠️ **LƯU Ý SỐNG CÒN KHI TRIỂN KHAI:**
>
> 1. **Tuyệt đối không thêm `--enforce-eager`**: Chế độ Eager sẽ vô hiệu hóa CUDA Graphs và làm tốc độ suy đoán tụt từ **> 100 tok/s xuống chỉ còn ~3 tok/s** do CPU launch overhead trên WSL2.
> 2. **Kiểm soát VRAM trên Desktop (`KV_MEM=3000000000`)**: Khi chạy trên máy tính cá nhân có bật màn hình/Chrome/IDE (chiếm ~2.5–3GB VRAM), bắt buộc gán `KV_MEM=3000000000` để tổng VRAM không vượt quá 21.5 GB. Tránh hiện tượng WDDM âm thầm chuyển dữ liệu sang RAM qua PCIe gây nghẽn tốc độ.
> 3. **Warmup lần đầu**: Lần đầu khởi động sau khi bật CUDA Graphs sẽ mất ~1–2 phút để Torch Inductor JIT và capture graph (lưu vào cache volume).

---

### Bước 3: Giải phóng VRAM (Tạm dừng model cũ nếu có)

Trước khi chạy Qwen3.8-27B, cần đảm bảo không có model khác chiếm VRAM GPU:

```powershell
# Nếu đang chạy Qwen3.5-9B-ToolHub:
cd D:\projects\Qwen3.5-9B-ToolHub
docker compose stop
```

### Bước 4: Khởi chạy dịch vụ qua Docker Compose

```powershell
cd D:\projects\qwen38-27b-rtx3090

# Khởi chạy chế độ Single-User (ưu tiên độ trễ cho Agent/Chat):
docker compose --profile single up -d
```

---

## 4. CHI TIẾT CÁC THAM SỐ CẤU HÌNH TỐI ƯU (KNOBS)

| Biến môi trường         | Giá trị mặc định | Giá trị đề xuất | Ý nghĩa & Tác dụng                                                                                                                |
| :-------------------------- | :-------------------: | :------------------: | :------------------------------------------------------------------------------------------------------------------------------------ |
| **`SPEC`**          |        `mtp`        |     `dflash2`     | Chọn engine suy đoán:`dflash2` (nhanh cho coding/quote) hoặc `mtp` (ổn định cho chat/logic tiếng Việt).                  |
| **`DFLASH_TOKENS`** |         `7`         | `7` (hoặc `15`) | Độ dài verify block. Đặt`7` cho chat tổng quát; đặt `15` khi cần sao chép context (Reproduction mode đạt 381 tok/s). |
| **`PREFIX_CACHE`**  |         `0`         |        `1`        | Tái sử dụng KV cache & GDN recurrent state. Giảm thời gian turn 2 từ 23s → 1s.                                                 |
| **`CTX`**           |       `fast`       |       `fast`       | `fast`: 64k context (bf16 KV, nhanh nhất). `long`: 150k context (fp8 KV). `huge`: 240k context (KVarN 4/2-bit).                |
| **`KV_MEM`**        |      Tự động      |    `3000000000`    | Cố định kích thước KV cache (~2.8GB), giúp VRAM duy trì an toàn ~21GB / 24GB trên máy có chạy Windows desktop.           |
| **`MAX_SEQS`**      |         `8`         |        `2`        | Số luồng xử lý đồng thời tối đa cho profile single-user.                                                                     |
| **`EXTRA_ARGS`**    |       (trống)       |       (trống)       | Tham số vLLM bổ sung.**KHÔNG** đặt `--enforce-eager`.                                                                    |
| **`INT8_ACT`**      |       `int8`       |       `int8`       | Sử dụng int8 Tensor Cores (dùng cho Batch profile).                                                                                |
| **`INT8_LAYERS`**   |        `mlp`        | `mlp` hoặc `.` | `mlp`: an toàn. `.`: int8 toàn bộ layer, thông lượng đạt **1.222 tok/s** (ở Batch mode).                           |

---

## 5. HƯỚNG DẪN SỬ DỤNG & TÍCH HỢP (USAGE GUIDE)

### A. Kiểm tra trạng thái Server (Health Check)

```powershell
# Kiểm tra Health:
curl.exe http://127.0.0.1:18020/health

# Kiểm tra danh sách Models:
curl.exe -s -H "Authorization: Bearer trolyao-qwen38-secret-key" http://127.0.0.1:18020/v1/models
```

---

### B. Tích hợp vào hệ thống Hermes Mini Offline

Chỉnh sửa file cấu hình [`Hermes Mini Offline/configs/models.yaml`](<file:///d:/projects/Hermes%20Mini%20Offline/configs/models.yaml>):

```yaml
models:
  qwen38-27b:
    provider: openai_compatible
    base_url: http://127.0.0.1:18020/v1
    model: qwen3.8-27b
    temperature: 0.2
    max_tokens: 4096
    timeout_seconds: 300
    strip_think: true
    tool_call_mode: native
    api_key_env: VLLM_API_KEY
```

---

### C. Ví dụ gọi API từ Python (Streaming & Non-Streaming)

```python
import urllib.request
import json

BASE_URL = "http://127.0.0.1:18020/v1/chat/completions"
API_KEY = "trolyao-qwen38-secret-key"

payload = {
    "model": "qwen3.8-27b",
    "messages": [
        {"role": "system", "content": "Bạn là chuyên gia thẩm định bồi thường bảo hiểm."},
        {"role": "user", "content": "Hãy phân tích điều khoản chi trả nội trú 80% trên hạn mức 100 triệu."}
    ],
    "max_tokens": 512,
    "temperature": 0.2
}

req = urllib.request.Request(
    BASE_URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
)

with urllib.request.urlopen(req) as response:
    result = json.loads(response.read().decode("utf-8"))
    print(result["choices"][0]["message"]["content"])
```

---

### D. Chuyển đổi linh hoạt giữa Chế độ Single-User và Batch

* **Khi phục vụ Chat / Agent cá nhân (Độ trễ thấp):**
  ```powershell
  cd D:\projects\qwen38-27b-rtx3090
  docker compose --profile batch down
  docker compose --profile single up -d
  ```
* **Khi phục vụ Xử lý dữ liệu hàng loạt / API Gateway nhiều người:**
  ```powershell
  cd D:\projects\qwen38-27b-rtx3090
  docker compose --profile single down
  docker compose --profile batch up -d
  ```

---

## 6. KẾT QUẢ BENCHMARK THỰC TẾ TRÊN RTX 3090 (ĐO THỰC TẾ 28/08/2026)

| Chỉ số kiểm thử                                              |              Kết quả thực tế đo được              |
| :--------------------------------------------------------------- | :-------------------------------------------------------: |
| **Time to First Token (TTFT)**                             |          **~320 – 450 ms** (< 0.5 giây)          |
| **Tốc độ Lập trình Python (Single-Stream Algorithm)** |               **~101.2 tokens/giây**               |
| **Tốc độ Suy luận Logic / Toán học (Single-Stream)** |           **~75.2 – 76.0 tokens/giây**           |
| **Tốc độ Nghiệp vụ Bảo hiểm KLAIM (Single-Stream)** |           **~74.1 – 76.2 tokens/giây**           |
| **Tốc độ Tái tạo/Sao chép Context (`LOOKUP=1`)**   |            **~260 – 381 tokens/giây**            |
| **Thông lượng đa luồng (Batch Mode - 64 concurrent)** |          **~1.035 – 1.222 tokens/giây**          |
| **Dung lượng VRAM tiêu thụ thực tế**                 | **~21.1 GB / 24.5 GB** (An toàn, không tràn RAM) |
| **Cửa sổ ngữ cảnh (Context Window)**                   | **24,576 tokens** (Cấu hình tối ưu cho desktop) |

---

## 7. TÀI LIỆU THAM CHIẾU LIÊN QUAN

* **[Hướng dẫn triển khai Linux Server chuyên dụng (Headless Ubuntu)](docs/HUONG_DAN_TRIEN_KHAI_LINUX_SERVER_CHUYEN_DUNG.md):** Bản thiết lập tối đa hóa hiệu năng (GPU_UTIL=0.93, 64k Context, KV_MEM=5.58GB, No-Async Scheduling) dành riêng cho máy chủ Linux độc lập không xuất hình desktop.
