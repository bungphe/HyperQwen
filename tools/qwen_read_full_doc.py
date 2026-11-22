#!/usr/bin/env python3
"""
Nạp 100% toàn văn tài liệu Quy tắc 9996 vào Qwen3.8-27B (RTX 3090)
để AI tự do đọc, suy nghĩ và tự phân tích toàn diện.
"""

import sys
import os
import json
import urllib.request
import time

sys.stdout.reconfigure(encoding='utf-8')

DOC_PATH = r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK\Quy tac BH\9996\Quy tac 9996_OCR_ScreenAI.md"
OUTPUT_PATH = r"d:\projects\qwen38-27b-rtx3090\docs\QWEN38_TU_PHAN_TICH_QUY_TAC_9996.md"
API_URL = "http://localhost:18020/v1/chat/completions"
API_KEY = "trolyao-qwen38-secret-key"

def main():
    print("=" * 80)
    print("📖 NẠP TOÀN BỘ TÀI LIỆU QUY TẮC 9996 CHO QWEN3.8-27B TỰ PHÂN TÍCH")
    print(f"📄 Nguồn: {DOC_PATH}")
    print("=" * 80)

    if not os.path.exists(DOC_PATH):
        print(f"❌ Không tìm thấy file: {DOC_PATH}")
        return

    with open(DOC_PATH, "r", encoding="utf-8", errors="ignore") as f:
        full_document = f.read()

    # Giữ nguyên 100% toàn văn tất cả 5 Chương nghiệp vụ của Quy tắc 9996
    # (Chương 1 Định nghĩa, Chương 2 Phạm vi, Chương 3 Loại trừ, Chương 4 Quy định chung, Chương 5 Bồi thường)
    if "PHỤ LỤC I:" in full_document:
        full_text_chapters = full_document[:full_document.rfind("PHỤ LỤC I:")]
    else:
        full_text_chapters = full_document

    print(f"📊 Kích thước tài liệu nạp vào: {len(full_text_chapters):,} ký tự (~{len(full_text_chapters.split()):,} từ)")
    print("📡 Đang nạp toàn văn 5 Chương nghiệp vụ Quy tắc 9996 sang Qwen3.8-27B (RTX 3090)...")

    messages = [
        {
            "role": "system",
            "content": "Bạn là chuyên gia AI cao cấp về thẩm định và bồi thường bảo hiểm sức khỏe. Hãy đọc kỹ toàn bộ văn bản quy tắc và viết trực tiếp báo cáo phân tích toàn diện bằng Markdown, trình bày mạch lạc, súc tích và có cấu trúc rõ ràng."
        },
        {
            "role": "user",
            "content": f"""Dưới đây là toàn văn các Chương Quy tắc Bảo hiểm Sức khỏe Doanh nghiệp Ưu Việt (Quyết định số 9996/QĐ-BHBV):

{full_text_chapters}

Hãy đọc toàn bộ văn bản trên và viết trực tiếp một Báo cáo Phân tích Chuyên sâu toàn diện (gồm: Cấu trúc sản phẩm, Quyền lợi cốt lõi, Điểm loại trừ, Thời gian chờ theo quy mô doanh nghiệp, Lưu ý giám định bồi thường)."""
        }
    ]

    payload = {
        "model": "qwen3.8-27b",
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 1500,
        "stream": True
    }

    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }
    )

    print("\n🤖 QWEN3.8-27B BẮT ĐẦU ĐỌC VÀ TRẢ LỜI (STREAMING):\n" + "-" * 80)
    
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    out_file = open(OUTPUT_PATH, "w", encoding="utf-8")

    t0 = time.time()
    token_count = 0
    in_reasoning = False

    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        print(f"\n❌ Lỗi API {e.code}: {e.read().decode('utf-8')}")
        out_file.close()
        return

    with resp:
        for line in resp:
            line_str = line.decode("utf-8").strip()
            if not line_str or line_str.startswith(":"):
                continue
            if line_str == "data: [DONE]":
                break
            if line_str.startswith("data: "):
                try:
                    chunk = json.loads(line_str[6:])
                    delta = chunk["choices"][0].get("delta", {})
                    
                    # Trích xuất token suy luận (vLLM sử dụng 'reasoning' hoặc 'reasoning_content')
                    reasoning_chunk = delta.get("reasoning") or delta.get("reasoning_content")
                    if reasoning_chunk:
                        if not in_reasoning:
                            sys.stdout.write("\n🧠 [AI Suy nghĩ / Reasoning]:\n")
                            out_file.write("## 🧠 Quá trình suy luận (Reasoning)\n\n")
                            in_reasoning = True
                        sys.stdout.write(reasoning_chunk)
                        sys.stdout.flush()
                        out_file.write(reasoning_chunk)
                        out_file.flush()

                    # Trích xuất nội dung phân tích chính thức
                    content_chunk = delta.get("content")
                    if content_chunk:
                        if in_reasoning:
                            sys.stdout.write("\n\n🎯 [Nội dung AI Phân tích]:\n")
                            out_file.write("\n\n---\n\n## 🎯 BÁO CÁO PHÂN TÍCH CHUYÊN SÂU TỪ QWEN3.8-27B\n\n")
                            in_reasoning = False
                        sys.stdout.write(content_chunk)
                        sys.stdout.flush()
                        out_file.write(content_chunk)
                        out_file.flush()
                        token_count += 1

                except json.JSONDecodeError:
                    pass

    out_file.close()
    elapsed = time.time() - t0
    print("\n\n" + "-" * 80)
    print(f"⏱️ Tổng thời gian: {elapsed:.2f}s | ⚡ Tốc độ: {token_count/elapsed:.1f} tok/s")
    print(f"💾 Đã lưu toàn bộ nội dung AI tự phân tích vào: {OUTPUT_PATH}")
    print("=" * 80)

if __name__ == "__main__":
    main()
