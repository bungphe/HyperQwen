import sys
import os
import json
import time

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.stdout.reconfigure(encoding='utf-8')

from agent.client import QwenClient
from agent.runner import AgentRunner
from agent.skills.builtins import BUILTIN_SKILLS

def run_agent_test():
    print("🚀 BẮT ĐẦU TEST KHẢ NĂNG GỌI TOOL & KỸ NĂNG CỦA LOCAL AGENT (QWEN3.8-27B)")
    print("=" * 70)

    client = QwenClient()
    runner = AgentRunner(client=client, tools=BUILTIN_SKILLS)

    def on_thought(t):
        if t.strip():
            print(f"🧠 [Thinking]: {t[:120]}...")

    def on_tool(name, args):
        print(f"⚙️  [Tool Call]: {name} với tham số: {args}")

    def on_res(name, res):
        print(f"📥 [Tool Output]: {res[:150]}...")

    tests = [
        {
            "name": "Test 1: Gọi Tool Tính Phí Bảo Hiểm",
            "prompt": "Hãy dùng công cụ tính phí bảo hiểm để tính phí cho khách hàng 50 tuổi, thuộc nhóm nghề nghiệp B, với hạn mức bảo hiểm là 500,000,000 VNĐ."
        },
        {
            "name": "Test 2: Gọi Tool Chạy Mã Python",
            "prompt": "Dùng công cụ execute_python để viết một script ngắn tính tổng các số nguyên tố nhỏ hơn 100 và in kết quả ra màn hình."
        }
    ]

    results = []
    for t in tests:
        print(f"\n📌 {t['name']}")
        print(f"📝 Prompt: {t['prompt']}")
        print("-" * 70)
        t0 = time.time()
        try:
            resp = runner.run(
                user_input=t["prompt"],
                on_thought=on_thought,
                on_tool_call=on_tool,
                on_tool_result=on_res
            )
            elapsed = time.time() - t0
            print(f"\n🤖 Qwen3.8-27B Trả lời:\n{resp.content}")
            print(f"\n⏱️ Thời gian: {elapsed:.2f}s | ⚡ Tốc độ: {resp.throughput:.1f} tok/s | 🔢 Tokens: {resp.usage.total_tokens}")
            results.append({"name": t["name"], "ok": True, "time": elapsed})
        except Exception as e:
            print(f"\n❌ Lỗi: {e}")
            results.append({"name": t["name"], "ok": False, "time": 0})

    print("\n" + "=" * 70)
    print("🏆 TỔNG KẾT AGENT TOOL CALLING:")
    for r in results:
        status = "✅ THÀNH CÔNG" if r["ok"] else "❌ THẤT BẠI"
        print(f"  - {r['name']}: {status} ({r['time']:.2f}s)")
    print("=" * 70)

if __name__ == "__main__":
    run_agent_test()
