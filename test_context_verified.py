import json
import time
import sys
import urllib.request

sys.stdout.reconfigure(encoding='utf-8')

API_URL = "http://127.0.0.1:18020/v1/chat/completions"
API_KEY = "trolyao-qwen38-secret-key"

def run_test(num_words):
    print(f"\n=======================================================", flush=True)
    print(f"🔥 KIỂM THỬ CONTEXT DÀI: ~{num_words:,} TỪ", flush=True)
    print(f"=======================================================", flush=True)
    base_sentence = "Điều khoản hợp đồng bảo hiểm sức khỏe Bảo Việt quy định chi trả bồi thường viện phí và phẫu thuật. "
    repeats = num_words // 18
    part1 = base_sentence * (repeats // 2)
    needle = "MÃ_BẢO_HIỂM_ĐẶC_BIỆT_VIP_8888"
    secret = f"\n\n[LƯU Ý QUAN TRỌNG: Mã phê duyệt hồ sơ VIP đặc biệt là: {needle}]\n\n"
    part2 = base_sentence * (repeats - repeats // 2)
    
    full_text = part1 + secret + part2
    prompt = f"Văn bản hợp đồng:\n{full_text}\n\nCâu hỏi: Hãy tìm và trả lời chính xác mã phê duyệt hồ sơ VIP đặc biệt trong văn bản trên là gì?"
    
    payload = {
        "model": "qwen3.8-27b",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 250,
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
    
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            t_total = time.time() - t0
            res = json.loads(resp.read().decode("utf-8"))
            usage = res.get("usage", {})
            metrics = res.get("metrics", {})
            msg = res["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning") or ""
            
            p_tokens = usage.get("prompt_tokens", 0)
            c_tokens = usage.get("completion_tokens", 0)
            ttft = metrics.get("time_to_first_token_ms", 0)
            tps = metrics.get("tokens_per_second", 0)
            
            print(f"✅ THÀNH CÔNG RỰC RỠ!", flush=True)
            print(f"📥 Số token Prompt thực tế: {p_tokens:,} tokens", flush=True)
            print(f"⚡ Thời gian TTFT (Prefill): {ttft/1000:.2f}s", flush=True)
            print(f"⚡ Tốc độ sinh Decode: {tps:.1f} tokens/s (Tổng thời gian: {t_total:.2f}s)", flush=True)
            print(f"🤖 Qwen3.8 Trả lời:\n{content.strip()}", flush=True)
            
            if needle in content or needle in reasoning:
                print(f"\n🎯 [ĐỐI SOÁT ĐỘ CHÍNH XÁC]: TRÍCH XUẤT CHÍNH XÁC 100% NEEDLE: '{needle}'!", flush=True)
            return True, p_tokens
    except Exception as e:
        print(f"❌ Thất bại: {e}", flush=True)
        return False, 0

if __name__ == "__main__":
    # Test 60,000 words (~73,000 tokens - VƯỢT XA TRẦN 50K CŨ)
    run_test(60000)
