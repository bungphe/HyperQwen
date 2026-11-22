import json
import time
import sys
import urllib.request

# Ensure UTF-8 output on Windows terminal
sys.stdout.reconfigure(encoding='utf-8')

API_URL = "http://localhost:18020/v1/chat/completions"
API_KEY = "trolyao-qwen38-secret-key"

TEST_PROMPTS = [
    {
        "title": "1. Test Suy Luận Logic & Toán Học",
        "prompt": "Một người nông dân mang một con sói, một con dê và một bắp cải qua sông bằng một chiếc thuyền chỉ chở được người nông dân và một thứ nữa. Làm sao để qua sông mà sói không ăn dê, dê không ăn bắp cải? Trả lời từng bước ngắn gọn."
    },
    {
        "title": "2. Test Lập Trình (Python Algorithm)",
        "prompt": "Viết một hàm Python tìm dãy con tăng liên tiếp dài nhất trong một mảng số nguyên. Giải thích độ phức tạp thời gian và không gian."
    },
    {
        "title": "3. Test Nghiệp Vụ Bảo Hiểm (KLAIM Domain Context)",
        "prompt": "Tóm tắt 3 nguyên tắc quan trọng nhất khi thực hiện ẩn danh hóa dữ liệu hồ sơ bồi thường bảo hiểm y tế (Claim Report PII Anonymization) theo tiêu chuẩn bảo mật."
    }
]

def run_test(title, prompt, max_tokens=2048):
    print(f"\n{'='*70}")
    print(f"📌 {title}")
    print(f"📝 Câu hỏi: {prompt}")
    print(f"{'-'*70}")

    payload = {
        "model": "qwen3.8-27b",
        "messages": [
            {"role": "system", "content": "Bạn là trợ lý AI thông minh, trả lời bằng tiếng Việt chính xác, tự nhiên và logic."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.5,
        "reasoning_effort": "medium",
        "thinking_token_budget": 1024,
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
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
        with urllib.request.urlopen(req, timeout=90) as response:
            t_total = time.time() - t0
            data = json.loads(response.read().decode("utf-8"))
            choice = data["choices"][0]["message"]
            finish_reason = data["choices"][0].get("finish_reason", "stop")
            content = (choice.get("content") or "").strip()
            reasoning = (choice.get("reasoning") or choice.get("reasoning_content") or "").strip()
            usage = data.get("usage", {})
            completion_tokens = usage.get("completion_tokens", len(content.split()))
            prompt_tokens = usage.get("prompt_tokens", 0)
            speed = completion_tokens / t_total if t_total > 0 else 0
            
            print(f"🤖 Qwen3.8-27B Trả lời (reasoning={len(reasoning)} chars, finish={finish_reason}):\n")
            print(content if content else "[EMPTY CONTENT]")
            print(f"\n📊 [Thống kê]")
            print(f"   ⚡ Tốc độ: {speed:.1f} tokens/s | 🔢 Output tokens: {completion_tokens} | 📥 Prompt tokens: {prompt_tokens} | ⏳ Tổng thời gian: {t_total:.2f}s")
            ok = bool(content) and finish_reason != "length"
            return ok, speed, completion_tokens
    except Exception as e:
        print(f"\n❌ Lỗi: {e}")
        return False, 0, 0

def main():
    print(f"🚀 BẮT ĐẦU KIỂM THỬ SUY LUẬN STREAMING VỚI QWEN3.8-27B + DFLASH2")
    print(f"🌐 Endpoint: {API_URL}")
    
    results = []
    for test in TEST_PROMPTS:
        ok, speed, tokens = run_test(test["title"], test["prompt"])
        results.append({"title": test["title"], "ok": ok, "speed": speed, "tokens": tokens})
        time.sleep(1)

    print(f"\n{'='*70}")
    print("🏆 TỔNG KẾT KẾT QUẢ KIỂM THỬ:")
    for r in results:
        status = "✅ THÀNH CÔNG" if r["ok"] else "❌ THẤT BẠI"
        print(f"  - {r['title']}: {status} ({r['speed']:.1f} tok/s, {r['tokens']} tokens)")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
