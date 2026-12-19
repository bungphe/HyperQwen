"""Benchmark tiếng Việt kế thừa phương pháp từ TensorSharp `qwen38-engine-bench/4`.

Hai kịch bản giá trị cao sát production KLAIM/Hermes (100% dữ liệu tổng hợp, không PII):
1. `long_order_quality`: chèn 5 mã điều khoản xáo trộn vào vị trí 5%/25%/50%/75%/95% của tài liệu
   tiếng Việt dài (~target_chars), kiểm tra đúng mã, đúng THỨ TỰ xuất hiện (`order`) và đúng phần tử
   liền trước/liền sau (`before_gamma`, `after_gamma`). Áp dụng quy tắc liệt kê đầy đủ schema/enum trong prompt.
2. `prefix_reuse`: đặt toàn bộ tài liệu cố định vào `system` (ăn Prefix Cache) và gửi 3 câu hỏi khác nhau
   ở `user`, đo `cached_tokens`, `ttft_drop`, `prefill_tok_s` (đã trừ cache) và `spec_delta`
   (`acceptance_rate`, `tokens_per_step`).

Mọi request greedy đều gửi tường minh `top_p=1.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0`
cùng `enable_thinking=False` và header `X-Client`.

Chạy:
    python bench/vi_long_order_and_cache_bench.py --url http://127.0.0.1:18021 --metrics-url http://127.0.0.1:18020/metrics
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import harness

CLAUSE_KEYS = ("alpha", "beta", "gamma", "delta", "epsilon")
WORDS_A = ("BAC", "DONG", "NAM", "TAY", "SON", "LAM", "MINH", "THIEN")
WORDS_B = ("HO", "HA", "VAN", "KHOA", "CHAU", "PHUC", "LONG", "KHANG")

FILLER_PARAS = (
    "Bên bảo hiểm cung cấp chương trình bảo hiểm sức khỏe nhóm cho nhân viên chính thức và người thân hợp lệ theo danh sách đăng ký đính kèm hợp đồng đã ký.",
    "Mọi thông báo biến động nhân sự tăng mới hoặc giảm giữa kỳ phải được bên mua bảo hiểm gửi bằng văn bản trước ngày làm việc quy định của tháng kế tiếp.",
    "Chi phí y tế hợp lý, cần thiết và theo thông lệ được thanh toán trong phạm vi giới hạn quyền lợi từng nhóm và không vượt quá số tiền bảo hiểm tối đa năm.",
    "Quy định về đồng chi trả, thời gian chờ và danh sách cơ sở y tế bảo lãnh viện phí được áp dụng theo phụ lục hiệu lực mới nhất đã được hai bên ký xác nhận.",
    "Các điều khoản sửa đổi bổ sung có hiệu lực sau sẽ thay thế phần nội dung tương ứng của hợp đồng gốc kể từ ngày hiệu lực ghi trên phụ lục đã ký.",
)


def _configure_harness(url: str, model: str) -> None:
    os.environ["VLLM_API"] = url.rstrip("/").removesuffix("/v1")
    os.environ["VLLM_MODEL"] = model
    if not os.environ.get("VLLM_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        env_file = REPO / ".env"
        if env_file.is_file():
            for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().startswith("VLLM_API_KEY="):
                    os.environ["VLLM_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")
                    break


def _greedy_payload(model: str, messages: list[dict[str, str]], max_tokens: int, response_format: dict[str, Any] | None = None) -> dict[str, Any]:
    p: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "seed": 1234,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if response_format is not None:
        p["response_format"] = response_format
    return p


def _build_haystack(target_chars: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    paras, total = [], 0
    idx = 0
    while total < target_chars:
        base = FILLER_PARAS[idx % len(FILLER_PARAS)]
        p = f"Mục tham khảo {idx + 1}: {base} Mã đoạn nội bộ REF-{rng.randint(1000, 9999)}."
        paras.append(p)
        total += len(p) + 2
        idx += 1
    return paras


def run_long_order_quality(model: str, target_chars: int, seed: int, metrics_url: str | None) -> dict[str, Any]:
    rng = random.Random(seed)
    codes = {k: f"{rng.choice(WORDS_A)}-{rng.choice(WORDS_B)}-{rng.randint(1000, 9999)}" for k in CLAUSE_KEYS}
    physical_order = list(CLAUSE_KEYS)
    rng.shuffle(physical_order)
    depths = (0.05, 0.25, 0.50, 0.75, 0.95)
    body = "\n\n".join(_build_haystack(target_chars, seed))

    pieces, start = [], 0
    for key, depth in zip(physical_order, depths):
        at = int(len(body) * depth)
        pieces.extend([body[start:at], f"\n\nGhi nhận phụ lục: mã điều khoản {key} là {codes[key]}.\n\n"])
        start = at
    pieces.append(body[start:])
    document = "".join(pieces)

    schema: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {
            "name": "vi_long_order_check",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "alpha": {"type": "string"},
                    "beta": {"type": "string"},
                    "gamma": {"type": "string"},
                    "delta": {"type": "string"},
                    "epsilon": {"type": "string"},
                    "order": {"type": "array", "items": {"type": "string", "enum": list(CLAUSE_KEYS)}},
                    "before_gamma": {"type": ["string", "null"], "enum": list(CLAUSE_KEYS) + [None]},
                    "after_gamma": {"type": ["string", "null"], "enum": list(CLAUSE_KEYS) + [None]},
                },
                "required": ["alpha", "beta", "gamma", "delta", "epsilon", "order", "before_gamma", "after_gamma"],
                "additionalProperties": False,
            },
        },
    }
    sys_msg = (
        "Đọc kỹ tài liệu và chỉ trả về JSON đúng các trường sau: "
        "alpha, beta, gamma, delta, epsilon (chép nguyên văn mã điều khoản), "
        "order (mảng gồm 5 tên trong tập alpha|beta|gamma|delta|epsilon theo đúng thứ tự xuất hiện từ đầu đến cuối tài liệu, không xếp theo bảng chữ cái), "
        "before_gamma và after_gamma (tên đứng liền trước/liền sau gamma trong tài liệu, hoặc null nếu không có)."
    )
    nonce = hashlib.sha256(f"order:{seed}".encode()).hexdigest()[:6]
    messages = [
        {"role": "system", "content": f"Phiên kiểm thử {nonce}. {sys_msg}"},
        {"role": "user", "content": f"<tai_lieu>\n{document}\n</tai_lieu>\n\nTrả về JSON kết quả."},
    ]
    payload = _greedy_payload(model, messages, max_tokens=256, response_format=schema)
    before = harness.spec_full(metrics_url) if metrics_url else None
    res = harness.stream_chat_metrics("/v1/chat/completions", payload, timeout=300,
                                      extra_headers={"X-Client": "qwen38-vi-order-cache-bench"})
    after = harness.spec_full(metrics_url) if metrics_url else None

    try:
        actual = json.loads(res["content"])
    except Exception:
        actual = None
    g_idx = physical_order.index("gamma")
    want_before = physical_order[g_idx - 1] if g_idx > 0 else None
    want_after = physical_order[g_idx + 1] if g_idx + 1 < len(physical_order) else None

    checks = {
        **{f"code_{k}": isinstance(actual, dict) and actual.get(k) == codes[k] for k in CLAUSE_KEYS},
        "order_exact": isinstance(actual, dict) and actual.get("order") == physical_order,
        "before_gamma": isinstance(actual, dict) and "before_gamma" in actual and actual.get("before_gamma") == want_before,
        "after_gamma": isinstance(actual, dict) and "after_gamma" in actual and actual.get("after_gamma") == want_after,
    }
    return {
        "scenario": "long_order_quality",
        "passed": all(checks.values()),
        "checks": checks,
        "request_sha256": harness.request_identity(payload)[:16],
        "prompt_tokens": res["prompt_tokens"],
        "cached_tokens": res["cached_tokens"],
        "completion_tokens": res["completion_tokens"],
        "ttft_s": round(res["ttft_s"], 3) if res["ttft_s"] is not None else None,
        "total_s": round(res["total_s"], 3),
        "prefill_tok_s": round(res["prefill_tok_s"], 1) if res["prefill_tok_s"] is not None else None,
        "spec": harness.spec_delta(before, after) if (before and after) else None,
    }


def run_prefix_reuse(model: str, target_chars: int, seed: int, metrics_url: str | None) -> dict[str, Any]:
    nonce = hashlib.sha256(f"cache:{seed}".encode()).hexdigest()[:6]
    paras = _build_haystack(target_chars, seed + 100)
    facts = [
        ("Ghi chú đặc biệt A: hạn khai báo tăng giảm năm 2026 là ngày 12 hàng tháng.",
         "Hạn khai báo tăng giảm năm 2026 là ngày mấy hàng tháng? Chỉ trả con số.", "12"),
        ("Ghi chú đặc biệt B: người phụ trách hợp đồng giả lập là mã cán bộ CB-742.",
         "Mã cán bộ phụ trách hợp đồng giả lập là gì? Chỉ trả đúng mã.", "CB-742"),
        ("Ghi chú đặc biệt C: tỷ lệ đồng chi trả phòng khám ngoại trú là 15%.",
         "Tỷ lệ đồng chi trả phòng khám ngoại trú là bao nhiêu phần trăm? Chỉ trả số.", "15"),
    ]
    for i, (fact, _, _) in enumerate(facts):
        paras.insert(int(len(paras) * (i + 1) / (len(facts) + 1)), fact)
    static_system = (
        f"Phiên {nonce}. Dưới đây là toàn bộ tài liệu cố định của hợp đồng giả lập:\n\n"
        "<records>\n" + "\n\n".join(paras) + "\n</records>\n\n"
        "Trả lời chính xác, ngắn gọn theo đúng tài liệu."
    )
    turns = []
    for i, (_, q, want) in enumerate(facts, start=1):
        payload = _greedy_payload(
            model,
            [{"role": "system", "content": static_system}, {"role": "user", "content": q}],
            max_tokens=32,
        )
        before = harness.spec_full(metrics_url) if metrics_url else None
        res = harness.stream_chat_metrics("/v1/chat/completions", payload, timeout=300,
                                          extra_headers={"X-Client": "qwen38-vi-order-cache-bench"})
        after = harness.spec_full(metrics_url) if metrics_url else None
        turns.append({
            "turn": i,
            "ok": want in (res["content"] or ""),
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "ttft_s": round(res["ttft_s"], 3) if res["ttft_s"] is not None else None,
            "total_s": round(res["total_s"], 3),
            "prefill_tok_s": round(res["prefill_tok_s"], 1) if res["prefill_tok_s"] is not None else None,
            "spec": harness.spec_delta(before, after) if (before and after) else None,
        })
    cold_ttft = turns[0]["ttft_s"]
    warm_ttfts = [t["ttft_s"] for t in turns[1:] if t["ttft_s"] and t["ttft_s"] > 0]
    warm_med = sorted(warm_ttfts)[len(warm_ttfts) // 2] if warm_ttfts else None
    return {
        "scenario": "prefix_reuse",
        "passed": all(t["ok"] for t in turns),
        "cold_ttft_s": cold_ttft,
        "warm_ttft_s": warm_med,
        "ttft_drop_x": round(cold_ttft / warm_med, 2) if (cold_ttft and warm_med) else None,
        "turns": turns,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Vietnamese long_order_quality + prefix_reuse bench (harness v2)")
    ap.add_argument("--url", default="http://127.0.0.1:18021")
    ap.add_argument("--metrics-url", default="http://127.0.0.1:18020/metrics")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--chars", type=int, default=42000, help="Synthetic Vietnamese doc length (~12k-16k tokens)")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    _configure_harness(args.url, args.model)
    m_url = args.metrics_url or None
    report = {
        "url": args.url,
        "model": args.model,
        "chars": args.chars,
        "seed": args.seed,
        "raw_or_pii_saved": False,
        "results": [
            run_long_order_quality(args.model, args.chars, args.seed, m_url),
            run_prefix_reuse(args.model, args.chars, args.seed, m_url),
        ],
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0 if all(r["passed"] for r in report["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
