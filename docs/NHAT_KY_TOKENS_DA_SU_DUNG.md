# Nhật ký token đã sử dụng — Qwen3.8-27B (RTX 3090)

Nguồn: endpoint `/metrics` của vLLM (cổng 18020, cần API key). Các bộ đếm là **tích lũy kể từ lúc container khởi động** và về 0 khi container restart, nên mỗi lần ghi phải ghi kèm thời điểm khởi động container.

Cách lấy số liệu:

```bash
K=<API key trong .env>
curl -s -H "Authorization: Bearer $K" localhost:18020/metrics | grep -E "^vllm:(prompt_tokens_total|prompt_tokens_by_source_total|generation_tokens_total|request_success_total)"
docker inspect -f '{{.State.StartedAt}}' qwen38-27b-rtx3090-single-1
```

## Lần ghi 2026-10-02 21:27 (+07)

Container `qwen38-27b-rtx3090-single-1` khởi động 2026-10-02 10:18 (+07), đã chạy khoảng 11 giờ 09 phút. Cấu hình lúc đó: MTP, `DRAFT_TOKENS=4`, `ASYNC_SCHED=1`, `MAX_LEN=40960`.

| Chỉ số | Giá trị |
|---|---|
| Token prompt (đầu vào) | 2.024.725 |
| — tính mới (`local_compute`) | 1.711.957 |
| — trúng prefix cache (`local_cache_hit`) | 312.768 (15,4%) |
| Token sinh ra (đầu ra) | 594.878 |
| **Tổng token (vào + ra)** | **2.619.603** |
| Số request thành công | 1.067 (1.050 `stop`, 17 `length`) |
| Request lỗi / abort | 0 |
| Trung bình mỗi request | ~1.897 token vào, ~557 token ra |

Ghi chú:
- 17 request kết thúc vì `length` (chạm giới hạn `max_tokens` hoặc `MAX_LEN`) — nếu đó là trích xuất tài liệu thì nên kiểm tra xem có bị cắt cụt không.
- Số liệu gộp mọi client gọi vào cổng 18020 (Hermes, KLAIM, bench...), không tách được theo client. Muốn tách theo client cần đặt log theo API key hoặc đếm ở lớp gọi.
- Lượt đo `bench/vi_bench.py` / `bench/vi_quality.py` trong ngày 02/10 cũng nằm trong con số này.
