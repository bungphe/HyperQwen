"""Bo do toc do tieng Viet cho may nha (RTX 3090): chat, code, trich xuat, tom tat, trich nguyen van, tool call.

Moi tac vu chay greedy (T=0, tat thinking), lap REPS lan; lan dau lam nong prefix cache, ket qua
bao cao la lan cuoi. Doc so lieu tu truong `metrics` cua response (can REQ_METRICS=1).

    python bench/vi_bench.py <tag> [--doc <file.md>] [--reps 2]

Ket qua: bench/results/vi_<tag>.json va bang tom tat in ra man hinh.
"""
import argparse
import json
import os
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DOC = Path(r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK"
                   r"\Quy tac BH\9996\Quy tac 9996.md")
URL = os.getenv("QWEN_API_URL", "http://127.0.0.1:18020/v1") + "/chat/completions"
MODEL = "qwen3.8-27b"
DOC_CHARS_EXTRACT = 18000
DOC_CHARS_LONG = 40000

TOOLS = [{
    "type": "function",
    "function": {
        "name": "tinh_phi_bao_hiem",
        "description": "Tinh phi bao hiem suc khoe theo hang rui ro, so tien bao hiem va tuoi.",
        "parameters": {
            "type": "object",
            "properties": {
                "hang_rui_ro": {"type": "string", "enum": ["A", "B", "C", "D"]},
                "so_tien_bh": {"type": "number"},
                "tuoi": {"type": "integer"},
            },
            "required": ["hang_rui_ro", "so_tien_bh", "tuoi"],
        },
    },
}]


def load_key() -> str:
    key = os.getenv("VLLM_API_KEY", "")
    if key:
        return key
    for line in (REPO / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("VLLM_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("Thieu VLLM_API_KEY (bien moi truong hoac .env)")


def build_tasks(doc: str) -> list[dict]:
    short_doc = doc[:DOC_CHARS_EXTRACT]
    long_doc = doc[:DOC_CHARS_LONG]
    return [
        {"name": "chat", "max_tokens": 500, "prompts": [
            "Giải thích bảo hiểm sức khỏe nhóm cho doanh nghiệp là gì, gồm những quyền lợi chính nào. Khoảng 350 từ.",
            "So sánh bồi thường trực tiếp tại bệnh viện (bảo lãnh viện phí) và bồi thường sau khi khách hàng tự thanh toán. Khoảng 350 từ.",
            "Viết email lịch sự gửi khách hàng doanh nghiệp, thông báo hồ sơ bồi thường đang thiếu hóa đơn VAT và giấy ra viện.",
        ]},
        {"name": "code", "max_tokens": 500, "prompts": [
            "Viết hàm Python đọc file Excel danh sách người được bảo hiểm (cột: họ tên, ngày sinh, số CCCD, gói), "
            "kiểm tra CCCD 12 chữ số và trả về danh sách lỗi. Có docstring và type hint.",
            "Viết câu lệnh SQL PostgreSQL thống kê tổng số tiền bồi thường theo tháng và theo gói bảo hiểm "
            "trong năm 2026 từ bảng claims(id, policy_id, package, approved_amount, approved_at).",
        ]},
        {"name": "extract", "max_tokens": 800, "prompts": [
            short_doc + "\n\nTừ văn bản trên, liệt kê dưới dạng JSON mảng các điều khoản loại trừ: "
            "mỗi phần tử gồm {\"dieu\": số điều/khoản, \"trich_dan\": câu trích NGUYÊN VĂN}. Chỉ trả JSON.",
        ]},
        {"name": "summary_long", "max_tokens": 500, "prompts": [
            long_doc + "\n\nTóm tắt các ý chính của quy tắc bảo hiểm trên bằng tiếng Việt, khoảng 300 từ.",
        ]},
        {"name": "quote_long", "max_tokens": 800, "prompts": [
            long_doc + "\n\nTrích NGUYÊN VĂN toàn bộ phần định nghĩa (các thuật ngữ) trong văn bản trên, "
            "giữ đúng từng chữ, không bình luận.",
        ]},
        {"name": "tool", "max_tokens": 200, "tools": TOOLS, "prompts": [
            "Tính phí bảo hiểm cho nhân viên 52 tuổi, hạng rủi ro B, số tiền bảo hiểm 200 triệu đồng.",
        ]},
    ]


def call(key: str, prompt: str, max_tokens: int, tools: list | None) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.loads(resp.read())
    wall = time.time() - t0
    m = data.get("metrics") or {}
    sd = m.get("speculative_decoding") or {}
    out = data["usage"]["completion_tokens"]
    gen_ms = m.get("generation_time_ms") or 0
    steps = sd.get("num_spec_steps") or 0
    return {
        "prompt_tokens": data["usage"]["prompt_tokens"],
        "out_tokens": out,
        "ttft_ms": m.get("time_to_first_token_ms"),
        "decode_tps": out / (gen_ms / 1000) if gen_ms else None,
        "accept_len": sd.get("mean_acceptance_length"),
        "step_ms": gen_ms / steps if steps else None,
        "wall_s": wall,
        "finish": data["choices"][0].get("finish_reason"),
    }


def vram_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--doc", default=str(DEFAULT_DOC))
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()

    key = load_key()
    doc = Path(args.doc).read_text(encoding="utf-8")
    results = {"tag": args.tag, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "tasks": {}}

    for task in build_tasks(doc):
        runs = []
        for prompt in task["prompts"]:
            last = None
            for rep in range(args.reps):
                r = call(key, prompt, task["max_tokens"], task.get("tools"))
                if rep == 0:
                    cold_ttft = r["ttft_ms"]
                last = r
            last["cold_ttft_ms"] = cold_ttft
            runs.append(last)
        results["tasks"][task["name"]] = {
            "runs": runs,
            "decode_tps": mean([r["decode_tps"] for r in runs]),
            "accept_len": mean([r["accept_len"] for r in runs]),
            "step_ms": mean([r["step_ms"] for r in runs]),
            "ttft_ms": mean([r["ttft_ms"] for r in runs]),
            "cold_ttft_ms": mean([r["cold_ttft_ms"] for r in runs]),
            "prompt_tokens": max(r["prompt_tokens"] for r in runs),
        }
    results["vram_mib_after"] = vram_mib()

    out_dir = REPO / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"vi_{args.tag}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")

    fmt = lambda v, p=1: "-" if v is None else f"{v:.{p}f}"
    print(f"\n[{args.tag}] VRAM sau khi chay: {results['vram_mib_after']} MiB")
    print(f"{'tac vu':<13}{'prompt':>8}{'tok/s':>8}{'accept':>8}{'step ms':>9}{'TTFT ms':>9}{'TTFT lanh':>11}")
    for name, t in results["tasks"].items():
        print(f"{name:<13}{t['prompt_tokens']:>8}{fmt(t['decode_tps']):>8}{fmt(t['accept_len'], 2):>8}"
              f"{fmt(t['step_ms']):>9}{fmt(t['ttft_ms'], 0):>9}{fmt(t['cold_ttft_ms'], 0):>11}")


if __name__ == "__main__":
    main()
