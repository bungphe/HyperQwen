#!/usr/bin/env python3
"""
Interactive CLI for Qwen3.8-27B Local Agent
Supports ReAct multi-step tool calling, reasoning visualization, and token stats.
"""

import sys
import os

# Ensure repo root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.stdout.reconfigure(encoding='utf-8')

from agent.client import QwenClient, Message
from agent.runner import AgentRunner
from agent.skills.builtins import BUILTIN_SKILLS

def print_banner():
    print("\n" + "=" * 75)
    print("🤖  QWEN3.8-27B LOCAL AGENT CLI (RTX 3090 + DFLASH2)")
    print("=" * 75)
    print("💡 Mô hình đang chạy cục bộ tại: http://localhost:18020/v1")
    print("🛠️  Công cụ có sẵn: execute_python, search_local_docs, inspect_doc_outline, read_local_doc, calculate_insurance_premium, analyze_claim_pii, bhsk_inspect_contract, bhsk_read_section, bhsk_analyze_contract")
    print("📌 Lệnh hỗ trợ: /tools (xem công cụ), /clear (xóa lịch sử), /exit (thoát)")
    print("-" * 75 + "\n")

def main():
    print_banner()

    client = QwenClient(
        base_url=os.getenv("QWEN_API_URL", "http://localhost:18020/v1"),
        api_key=os.getenv("VLLM_API_KEY", "trolyao-qwen38-secret-key")
    )

    runner = AgentRunner(
        client=client,
        tools=BUILTIN_SKILLS
    )

    history = []

    def on_thought(thought_text):
        if thought_text.strip():
            print(f"\n🧠 [Tư duy / Reasoning]:\n{thought_text.strip()}\n")

    def on_tool_call(tool_name, arguments):
        print(f"\n⚙️  [Gọi công cụ]: {tool_name}({arguments})")

    def on_tool_result(tool_name, result):
        print(f"📥 [Kết quả {tool_name}]: {result[:200]}{'...' if len(result) > 200 else ''}\n")

    while True:
        try:
            user_prompt = input("👤 Bạn: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Tạm biệt!")
            break

        if not user_prompt:
            continue

        if user_prompt.lower() in ("/exit", "exit", "quit", ":q"):
            print("👋 Tạm biệt!")
            break
        elif user_prompt.lower() == "/clear":
            history = []
            print("🧹 Đã xóa lịch sử hội thoại.\n")
            continue
        elif user_prompt.lower() == "/tools":
            print("\n📋 Danh sách công cụ khả dụng:")
            for t in BUILTIN_SKILLS:
                print(f"  - {t.name}: {t.description}")
            print()
            continue

        print("\n⏳ Đang suy luận...", end="\r", flush=True)

        try:
            response = runner.run(
                user_input=user_prompt,
                conversation_history=history,
                on_thought=on_thought,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result
            )

            print(f"\n🤖 Qwen3.8-27B:\n{response.content}")
            print(f"\n📊 [Stats: {response.throughput:.1f} tok/s | Tokens: {response.usage.total_tokens} | Time: {response.latency:.2f}s]\n")

            history.append(Message(role="user", content=user_prompt))
            history.append(Message(role="assistant", content=response.content))

        except Exception as e:
            print(f"\n❌ Lỗi: {e}\n")

if __name__ == "__main__":
    main()
