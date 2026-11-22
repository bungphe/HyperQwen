# HƯỚNG DẪN TRIỂN KHAI VÀ TỐI ƯU HÓA QWEN3.8-27B TRÊN LINUX SERVER CHUYÊN DỤNG (HEADLESS)
## Kiến trúc: NVIDIA RTX 3090 (24 GB) + vLLM 0.28 (HyperQwen) + DFlash2 Speculative Decoding

> **Tài liệu tham chiếu chuẩn cho môi trường Production**  
> **Ngày lập:** 19/09/2026  
> **Phạm vi:** Triển khai độc lập trên máy chủ Linux Ubuntu Server (không màn hình, không GUI Xorg/Wayland), phục vụ cho các AI Agent (Hermes Mini, DeepSeek Harness, KLAIM Platform).

---

## 1. TỔNG QUAN & PHÂN BIỆT MÔI TRƯỜNG

Khi vận hành mô hình 27 tỷ tham số (`Qwen3.8-27B`) trên card đồ họa đơn **RTX 3090 24 GB**, bài toán sống còn là **quản lý ngân sách VRAM**:

| Yếu tố so sánh | Windows 11 Desktop (WSL2 / Docker) | Linux Server chuyên dụng (Headless Ubuntu) |
| :--- | :--- | :--- |
| **Mục đích** | Máy cá nhân vừa làm việc vừa test | Máy chủ Production chuyên biệt phục vụ API |
| **VRAM do HĐH chiếm dụng** | **2.5 – 3.8 GB** (`dwm.exe`, Browser, IDE...) | **< 150 MB** (Thuần terminal/SSH, không Xorg) |
| **VRAM thực tế cho vLLM** | Chỉ còn ~20.2 – 21.0 GB | **Tối đa 23.8 GB** |
| **`GPU_UTIL` an toàn** | **`0.82` – `0.84`** (nếu lên 0.93 sẽ văng OOM ngay) | **`0.93`** (Khai thác tối đa năng lực card) |
| **Context Length tối đa** | 20,480 – 24,576 tokens | **65,536 tokens (64k)** |
| **Dung lượng KV Cache** | 2.5 – 3.0 GB | **~5.58 GB (`KV_MEM=5583457484`)** |
| **Tốc độ sinh token thực tế**| ~82 – 95 tok/s | **120 – 138 tok/s** |

---

## 2. CẤU HÌNH "CHUẨN VÀNG" (GOLDEN PRODUCTION CONFIG) CHO LINUX SERVER

Cấu hình dưới đây là điểm cân bằng thực dụng hoàn hảo nhất hiện nay: **DFlash2 + Context 64k + Prefix Cache + Tắt Async Scheduling**.

### 2.1. File `.env` mẫu cho Linux Server

```ini
# ==============================================================================
# QWEN3.8-27B DEDICATED LINUX SERVER CONFIGURATION (RTX 3090 24GB HEADLESS)
# ==============================================================================
PORT=18020
MODELS_DIR=./models

# Authentication
VLLM_API_KEY=trolyao-qwen38-secret-key
VERIFY=0

# --- CẤU HÌNH MODEL & SPECULATIVE DECODING ---
MODEL=models/Qwen3.8-27B-W4A16-AutoRound-fast
SPEC=dflash2
CTX=fast
DFLASH_TOKENS=7

# --- BỘ ĐỆM & TỐI ƯU SUY LUẬN ---
PREFIX_CACHE=1
ASYNC_SCHED=0
GPU_UTIL=0.93
KV_MEM=5583457484
MAX_LEN=65536
DFLASH_MAX_LEN=65536
MAX_SEQS=4
max-num-batched-tokens=2048

# --- TÍNH NĂNG PHỤ TRỢ & ỔN ĐỊNH ---
VISION=0
WARMUP=1
REQ_METRICS=1
SSE_KEEP_ALIVE=30
VLLM_DFLASH2_CHAIN=1

# --- LINUX KERNEL & DRIVER SETTINGS ---
EXTRA_ARGS=
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
```

### 2.2. Chi tiết giải trình kỹ thuật cho từng thông số

1. **`MODEL=models/Qwen3.8-27B-W4A16-AutoRound-fast`:**
   - Phiên bản lượng tử hóa `-fast` (AutoRound W4A16 + Marlin kernels).
   - Tiết kiệm ~15% VRAM so với bản chuẩn, để lại tới 5.2 GiB cho KV Cache pool (đủ nạp context 64k).
2. **`SPEC=dflash2` & `DFLASH_TOKENS=7`:**
   - Sử dụng Speculative Drafter DFlash2 với số draft token cố định $k=7$ mỗi bước.
   - Nhanh hơn MTP khoảng 10–15% trên các prompt chat thực tế (~132 tok/s so với ~118 tok/s).
   - Độ dài block kiểm tra cố định (constant length) giúp tương thích hoàn hảo với Prefix Cache.
3. **`CTX=fast`:**
   - Dùng BF16 KV Cache kết hợp FlashAttention-2.
   - Tránh hoàn toàn việc kích hoạt FP8 KV + FlashInfer (vốn có lịch sử gây lỗi treo phần cứng `Xid 31` trên kiến trúc Ampere GA102 của RTX 3090).
4. **`ASYNC_SCHED=0` (`--no-async-scheduling`):**
   - **Phát hiện quan trọng nhất về độ ổn định (Issue #107, #121):** vLLM 0.28 bật async scheduling mặc định. Khi kết hợp với speculative decoding, nó gây hiện tượng deadlock/wedge ngẫu nhiên khi có nhiều request đồng thời.
   - Chuyển sang synchronous scheduling triệt tiêu hoàn toàn lỗi này (49 giờ ngâm tải không có lỗi), trong khi chi phí chỉ làm chậm <1% ở batch 1.
5. **`PREFIX_CACHE=1`:**
   - Cốt lõi cho AI Agent (Hermes / KLAIM). Với văn bản hợp đồng hoặc system prompt 25k tokens, lượt gọi tiếp theo tái sử dụng cache, giảm thời gian TTFT (Time To First Token) từ 22.4 giây xuống **0.56 giây**.
6. **`GPU_UTIL=0.93` & `KV_MEM=5583457484` (~5.58 GB):**
   - Trên Linux Headless, HĐH không tốn VRAM. Cấp phát 93% VRAM (~22.32 GB) cho vLLM và ghim chặt (pin) vùng nhớ KV Cache 5.58 GB để không bị phân mảnh khi chạy dài ngày.
7. **`MAX_LEN=65536` (64k) & `MAX_SEQS=4`:**
   - Nhờ kiến trúc lai DeltaNet + GQA (chỉ có 4 KV-heads) của Qwen3.8, KV Cache cực nhẹ. 5.58 GB VRAM đủ sức chứa 64k context cho 1 sequence dài, hoặc phục vụ song song tới 4 sequences kích thước thông thường.
8. **`VISION=0` (`--language-model-only`):**
   - Tắt vision tower, tiết kiệm ngay **0.85 GB VRAM**. Nếu cần OCR/Vision (ví dụ captcha), hãy trỏ sang Ollama chạy model nhỏ riêng biệt (`qwen3.5:4b`).
9. **`WARMUP=1`:**
   - Kích hoạt `bench/warmup.sh` tự động biên dịch trước các Triton kernels và nạp CUDA Graphs ngay khi server boot. Tránh việc request đầu tiên của người dùng bị khựng 20–30 giây do JIT compilation.
10. **`SSE_KEEP_ALIVE=30`:**
    - Gửi gói ping mỗi 30 giây để giữ kết nối HTTP/SSE không bị ngắt qua Nginx, Cloudflare hoặc FastAPI reverse proxy khi prefill tài liệu dài.

---

## 3. BA (03) PROFILE CHUYÊN BIỆT THEO WORKLOAD

Tùy vào nghiệp vụ triển khai trên Linux Server, có thể chọn 1 trong 3 profile sau:

```
+---------------------------------------------------------------------------------------+
|  PROFILE 1: KHUYẾN NGHỊ CHUNG (Mặc định)                                             |
|  - Cấu hình: dflash2 + fast (BF16) + 64k + no-async                                  |
|  - Tốc độ: ~130 tok/s C1.                                                             |
|  - Đánh đổi: Cân bằng hoàn hảo nhất giữa tốc độ, độ ổn định và tiêu thụ VRAM.        |
+---------------------------------------------------------------------------------------+
|  PROFILE 2: TÀI LIỆU DÀI 120–150K (Ưu tiên ổn định)                                   |
|  - Cấu hình: dflash2 + long (Int8 KV) + DFLASH_TOKENS=7 + no-async                   |
|  - Biến đổi: CTX=long, MAX_LEN=150000, MAX_SEQS=2                                   |
|  - Đánh đổi: Dùng int8_per_token_head + Triton. Tránh FlashInfer, không bao giờ      |
|              crash nhưng ở context 60k+ tốc độ prefill giảm ~44%.                     |
+---------------------------------------------------------------------------------------+
|  PROFILE 3: TÀI LIỆU DÀI 150K (Ưu tiên tốc độ ở chiều sâu)                            |
|  - Cấu hình: mtp + long (FP8 KV) + DRAFT_TOKENS=3 + no-async                         |
|  - Biến đổi: SPEC=mtp, CTX=long, DRAFT_TOKENS=3, MAX_LEN=150000                     |
|  - Đánh đổi: Dùng FP8 KV + FlashInfer nhanh hơn Profile 2. BẮT BUỘC DRAFT_TOKENS=3   |
|              (tuyệt đối không dùng k=4 vì gây lỗi illegal-memory-access).            |
+---------------------------------------------------------------------------------------+
```

---

## 4. DANH SÁCH CÁC "BẪY KỸ THUẬT" TUYỆT ĐỐI TRÁNH

1. ❌ **Không đặt `MAX_LEN=170000–190000`:**
   - Ở mức 170k context trên RTX 3090, hệ số an toàn KV chỉ còn 1.01×. Mức 190k không thể boot trên phần lớn card 3090. Trần tối đa được hỗ trợ an toàn là **150k**.
2. ❌ **Không dùng `CTX=huge` (KVarN) nếu tài liệu dưới 150k:**
   - KVarN nén context cực sâu nhưng ở 112k context tốc độ decode tụt từ 68 tok/s xuống còn 32 tok/s. Chỉ dùng khi tài liệu bắt buộc phải vượt 150k.
3. ❌ **Không bật KV CPU Offload (`KV_OFFLOAD=1`):**
   - Với context 64k hoàn toàn không cần offload. Việc offload sang RAM qua khe PCIe tạo ra hàng trăm GB/giờ lưu lượng bus, làm nghẽn toàn bộ hệ thống.
4. ❌ **Không dùng `DFLASH_TOKENS=15` cho chat thông thường:**
   - $k=15$ chỉ tăng thêm 1% tốc độ với văn xuôi thông thường nhưng làm tụt context tối đa từ 64k xuống 56k và giảm số slot request từ 8 xuống 4. Chỉ dùng khi mô hình chuyên làm nhiệm vụ copy/refactor code (tốc độ copy có thể đạt ~382 tok/s).
5. ❌ **Không đặt `max-num-batched-tokens=8192`:**
   - Giữ nguyên `2048`. Đặt 4096 làm giảm pool KV 2.4%, còn 8192 sẽ bị từ chối boot trên GPU 24GB.
6. ❌ **Không vội nâng cấp lên vLLM 0.29 khi chưa kiểm chứng:**
   - Giữ nguyên bản **vLLM 0.28 patched HyperQwen**. vLLM 0.29 chưa chứng minh giải quyết triệt để Issue #107 và đường DFlash2/int8 thực tế bị chậm hơn một chút.

---

## 5. HƯỚNG DẪN CÀI ĐẶT & CHẠY TRÊN UBUNTU SERVER 22.04/24.04

### Bước 1: Chuẩn bị Hệ điều hành & Khóa xung GPU

Chạy các lệnh sau trên Linux Host:

```bash
# 1. Cài đặt Driver NVIDIA Server bản ổn định (>= 535)
sudo apt update && sudo apt install -y nvidia-driver-535-server nvidia-utils-535-server

# 2. Khởi động chế độ Persistence Mode (BẮT BUỘC để giữ driver luôn nạp)
sudo nvidia-smi -pm 1

# 3. Khóa công suất TDP (Khuyến nghị 250W - 300W để chạy 24/7 mát mẻ và bền GPU)
sudo nvidia-smi -pl 280

# 4. Kiểm tra trạng thái GPU (Bộ nhớ trống phải đạt ~23.8 GB)
nvidia-smi
```

### Bước 2: Triển khai qua Docker Compose (Khuyên dùng)

1. Clone repo và cấu hình file `.env` theo mục 2.1:
   ```bash
   git clone https://github.com/syv-ai/qwen38-27b-rtx3090.git
   cd qwen38-27b-rtx3090
   cp .env.example .env
   # Chỉnh sửa .env theo cấu hình Golden Config ở trên
   ```

2. Tải và lượng tử hóa mô hình (nếu chạy lần đầu):
   ```bash
   docker compose run --rm prepare
   ```

3. Khởi động service `single` ở chế độ background:
   ```bash
   docker compose --profile single up -d
   ```

4. Theo dõi log khởi động & tiến trình Warmup:
   ```bash
   docker compose logs -f single
   ```

### Bước 3: Triển khai Native qua Systemd (Tùy chọn không dùng Docker)

Tạo file dịch vụ systemd tại `/etc/systemd/system/qwen-serving.service`:

```ini
[Unit]
Description=Qwen3.8-27B vLLM Serving on RTX 3090
After=network.target nvidia-persistenced.service

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/qwen38-27b-rtx3090
EnvironmentFile=/home/ubuntu/qwen38-27b-rtx3090/.env
ExecStartPre=/bin/bash -c 'until [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1000 ]; do sleep 1; done'
ExecStart=/bin/bash single-user/qwen-server.sh
Restart=always
RestartSec=10
TimeoutStartSec=900
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
```

Kích hoạt và chạy dịch vụ:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now qwen-serving.service
sudo journalctl -u qwen-serving.service -f
```

---

## 6. LỆNH KIỂM TRA HIỆU NĂNG NHANH (SMOKE TEST)

Sau khi server báo `HTTP 200 OK` tại `http://localhost:18020/health`, chạy kiểm tra từ client:

```bash
# 1. Kiểm tra danh sách model
curl -s http://localhost:18020/v1/models -H "Authorization: Bearer trolyao-qwen38-secret-key"

# 2. Chạy test inference đo lường tốc độ (đạt chuẩn nếu > 85-120 tok/s)
python test_inference.py
```

---
*Tài liệu này lưu trữ toàn bộ tri thức thực nghiệm đã được kiểm chứng độc lập trên hệ thống KLAIM và HyperQwen.*
