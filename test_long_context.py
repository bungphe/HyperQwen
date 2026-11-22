import json
import time
import sys
import urllib.request

# Ensure UTF-8 output on Windows terminal
sys.stdout.reconfigure(encoding='utf-8')

API_URL = "http://localhost:18020/v1/chat/completions"
API_KEY = "trolyao-qwen38-secret-key"

def test_context_depth(target_tokens=40000):
    print(f"\n{'='*75}")
    print(f"🧪 KIỂM THỬ KHẢ NĂNG TIẾP NHẬN NGỮ CẢNH DÀI: ~{target_tokens} TOKENS")
    print(f"{'='*75}")

    # Tạo một đoạn tài liệu dài giả lập (hợp đồng bảo hiểm + chèn thông tin bí mật ở giữa)
    needle = "MÃ_BÍ_MẬT_BỒI_THƯỜNG_2026_X99"
    filler_sentence = "Điều khoản bổ sung: Bên mua bảo hiểm có trách nhiệm thông báo bằng văn bản cho doanh nghiệp bảo hiểm trong vòng 15 ngày làm việc khi có bất kỳ sự thay đổi nào về thông tin người được bảo hiểm hoặc rủi ro được bảo hiểm. "
    
    # Tính toán số lần lặp để đạt target_tokens (mỗi câu khoảng 45 tokens)
    repeats = target_tokens // 40
    part1_repeats = repeats // 2
    part2_repeats = repeats - part1_repeats

    doc_part1 = filler_sentence * part1_repeats
    doc_needle = f"\n\n[DỮ LIỆU ĐẶC BIỆT CẦN TÌM: Mã số phê duyệt bồi thường đặc biệt của hồ sơ VIP là: {needle}]\n\n"
    doc_part2 = filler_sentence * part2_repeats

    full_context = doc_part1 + doc_needle + doc_part2
    prompt = f"Dưới đây là một hợp đồng bảo hiểm rất dài. Hãy đọc kỹ toàn bộ văn bản và cho tôi biết: Mã số phê duyệt bồi thường đặc biệt của hồ sơ VIP là gì?\n\nVăn bản:\n{full_context}"

    payload = {
        "model": "qwen3.8-27b",
        "messages": [
            {"role": "system", "content": "Bạn là chuyên gia trích xuất dữ liệu tài liệu bảo hiểm. Hãy tìm chính xác mã bí mật được giấu trong tài liệu và trả lời ngắn gọn."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 150,
        "temperature": 0.1
    }

    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }
    )

    print(f"⏳ Đang gửi request với độ dài văn bản ~{len(full_context)} ký tự...")
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            t_total = time.time() - t0
            data = json.loads(response.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = msg.get("content", "")
            reasoning = msg.get("reasoning", "")
            usage = data.get("usage", {})
            metrics = data.get("metrics", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            ttft = metrics.get("time_to_first_token_ms", 0)
            tps = metrics.get("tokens_per_second", 0)

            print(f"\n✅ ĐÃ NHẬN PHẢN HỒI THÀNH CÔNG!")
            print(f"📥 Prompt tokens thực tế: {prompt_tokens:,} tokens")
            print(f"⚡ Thời gian TTFT (Prefill): {ttft/1000:.2f}s")
            print(f"⚡ Tốc độ sinh Decode: {tps:.1f} tokens/s (Tổng thời gian: {t_total:.2f}s)")
            print(f"\n🤖 Nội dung trả lời:\n{content}")
            
            if needle in content or needle in reasoning:
                print(f"\n🎯 [KẾT QUẢ ĐỐI SOÁT]: TRÍCH XUẤT CHÍNH XÁC 100% CỤM KIM TRONG BỌC ('{needle}')!")
                return True, prompt_tokens, tps
            else:
                print(f"\n⚠️ Không tìm thấy needle trong output.")
                return False, prompt_tokens, tps
    except Exception as e:
        print(f"\n❌ Lỗi khi gọi API: {e}")
        return False, 0, 0

if __name__ == "__main__":
    # Test mức 40k tokens (vượt qua mức 32k cũ)
    test_context_depth(target_tokens=40000)
    # Test mức 70k tokens (vượt qua mức 50k trần cũ)
    test_context_depth(target_tokens=70000)

