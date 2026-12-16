#!/usr/bin/env python3
"""
Interactive CLI cho Qwen3.8-27B Offline Agent (đọc chứng từ, PDF, OCR, Excel & tự điều tra hồ sơ).

Mặc định chỉ mở các công cụ đọc (read-only), KHÔNG thực thi mã tùy ý, KHÔNG in suy luận nội bộ
trừ khi bật `--debug-reasoning`, và hiển thị tiến độ ngắn gọn kèm bằng chứng kiểm chứng.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List

# Đảm bảo root của repo nằm trong sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from agent.client import Message, QwenClient
from agent.runner import AgentRunner, PROMPT_VERSION
from agent.skills.builtins import BUILTIN_SKILLS, create_workspace_skills


def print_banner(base_url: str, tool_count: int, roots: List[Path]) -> None:
    print("\n" + "=" * 78)
    print(f"🤖  QWEN3.8-27B OFFLINE AGENT CLI ({PROMPT_VERSION})")
    print("=" * 78)
    print(f"🔌 Endpoint cục bộ : {base_url}")
    print(f"🛠️  Công cụ read-only: {tool_count} công cụ (Chứng từ/PDF/OCR + 12 công cụ Excel + BHSK)")
    if roots:
        print(f"📁 Phạm vi hồ sơ   : {', '.join(str(r) for r in roots)}")
    print("📌 Lệnh hỗ trợ     : /tools | /evidence | /trace | /clear | /exit")
    print("-" * 78 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3.8-27B Offline Agent CLI")
    parser.add_argument(
        "--root",
        action="append",
        default=[],
        help="Thư mục phạm vi hồ sơ được phép truy cập (có thể truyền nhiều lần).",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("QWEN_API_URL", "http://127.0.0.1:18020/v1"),
        help="URL vLLM OpenAI-compatible cục bộ.",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Bật chế độ reasoning nội bộ của Qwen3.8.",
    )
    parser.add_argument(
        "--debug-reasoning",
        action="store_true",
        help="Hiển thị log kỹ thuật & suy luận nội bộ (chỉ dùng cho debug kỹ thuật).",
    )
    args = parser.parse_args()

    roots = [Path(r).expanduser().resolve() for r in args.root] if args.root else []
    tools = create_workspace_skills(roots) if roots else list(BUILTIN_SKILLS)

    print_banner(args.base_url, len(tools), roots)

    client = QwenClient(
        base_url=args.base_url,
    )

    runner = AgentRunner(
        client=client,
        tools=tools,
        read_only=True,
        enable_thinking=args.thinking,
        dynamic_tool_routing=True,
    )

    history: List[Message] = []

    def on_progress(msg: str) -> None:
        print(f"  {msg}", flush=True)

    def on_thought(thought_text: str) -> None:
        if args.debug_reasoning and thought_text.strip():
            print(f"\n[debug-reasoning]\n{thought_text.strip()}\n")

    def on_tool_call(tool_name: str, arguments: dict) -> None:
        if args.debug_reasoning:
            print(f"  [tool-call] {tool_name}({arguments})")

    def on_tool_result(tool_name: str, result: str) -> None:
        if args.debug_reasoning:
            preview = result[:220] + ("..." if len(result) > 220 else "")
            print(f"  [tool-result] {tool_name}: {preview}")

    while True:
        try:
            user_prompt = input("👤 Bạn: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Tạm biệt!")
            break

        if not user_prompt:
            continue

        cmd = user_prompt.lower()
        if cmd in ("/exit", "exit", "quit", ":q"):
            print("👋 Tạm biệt!")
            break
        if cmd == "/clear":
            history = []
            print("🧹 Đã xóa lịch sử hội thoại.\n")
            continue
        if cmd == "/tools":
            print("\n📋 Danh sách công cụ read-only khả dụng:")
            for t in tools:
                print(f"  - [{t.category}] {t.name}: {t.description}")
            print()
            continue
        if cmd == "/evidence":
            trace = runner.last_trace
            if not trace or not trace.evidence:
                print("\n(Chưa có bằng chứng được ghi nhận ở lượt gần nhất.)\n")
            else:
                print(f"\n🔎 Bằng chứng kiểm chứng ({len(trace.evidence)} mục):")
                for i, ev in enumerate(trace.evidence, 1):
                    loc = ev.get("cellRange") or (f"trang {ev.get('page')}" if ev.get("page") is not None else "")
                    print(
                        f"  {i}. HĐ {ev.get('contractId') or '—'} | {ev.get('contractVersion') or ev.get('documentVersion') or '—'} | "
                        f"{ev.get('fileName') or '—'} | {ev.get('sheet') or ''} {loc} [{ev.get('verificationStatus')}]"
                    )
                print()
            continue
        if cmd == "/trace":
            trace = runner.last_trace
            if not trace:
                print("\n(Chưa có dấu vết lượt chạy gần nhất.)\n")
            else:
                print(
                    f"\n🧭 Trace: iterations={trace.iterations}, tool_calls={len(trace.tool_calls_executed)}, "
                    f"blocked_dups={trace.duplicate_calls_blocked}, compressions={trace.context_compressions}, "
                    f"stopped={trace.stopped_reason}\n"
                )
            continue

        print()
        try:
            response = runner.run(
                user_input=user_prompt,
                conversation_history=history,
                on_progress=on_progress,
                on_thought=on_thought,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result,
            )

            print(f"\n🤖 Qwen3.8-27B:\n{response.content}")
            trace = runner.last_trace
            ev_count = len(trace.evidence) if trace else 0
            print(
                f"\n📊 [Stats: {response.throughput:.1f} tok/s | Tokens: {response.usage.total_tokens} "
                f"| Time: {response.latency:.2f}s | Evidence: {ev_count} nguồn]\n"
            )

            history.append(Message(role="user", content=user_prompt))
            history.append(Message(role="assistant", content=response.content))
        except Exception as e:
            print(f"\n❌ Lỗi: {e}\n")


if __name__ == "__main__":
    main()
