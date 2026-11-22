"""Do chat luong trich xuat hop dong tieng Viet (truoc/sau khi doi cau hinh), cham tu dong.

    python bench/vi_quality.py run <tag>          # chay va luu bench/results/vi_quality_<tag>.json
    python bench/vi_quality.py compare <a> <b>    # so hai lan chay

Cham: JSON hop le, ty le trich dan "nguyen van" co that trong tai lieu goc, do trung voi lan chay khac.
Moi prompt mo dau bang ma ngau nhien de prefix cache khong lam sai TTFT (do prefill lanh).
"""
import json
import re
import sys
import time
import uuid
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vi_bench import URL, MODEL, REPO, load_key  # noqa: E402

DOC_ROOT = Path(r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK")
DOCS = [
    "Bo mau hop dong_Thang gui/1.HỢP ĐỒNG NHÂN VIÊN.md",
    "Bo mau hop dong_Tung gui/6028/KH Z - Mẫu 6028.md",
    "Bo mau hop dong_Tung gui/9996/KH X - Mẫu 9996.md",
    "Bo mau hop dong_Duong gui/Hop dong mau_Duong_1739.md",
    "Bo mau hop dong_Thang gui/2.BẢNG QUYỀN LỢI.md",
    "Bo mau hop dong_Minh gui/2.1 KH T_Draft_Policy_Benefits_One_EE_Final.md",
]
DOC_CHARS = 16000
MIN_QUOTE_CHARS = 10

TASKS = {
    # ten bai: (tu khoa dinh vi doan van, yeu cau)
    "loai_tru": (r"loại trừ|không chi trả|không thuộc phạm vi",
        "Liệt kê tối đa 12 điều khoản loại trừ bảo hiểm có trong văn bản trên. Trả về JSON mảng, mỗi phần tử "
        "{\"muc\": số mục/điều, \"trich_dan\": câu trích NGUYÊN VĂN từ văn bản}. Luôn trả JSON mảng (có thể rỗng), không giải thích."),
    "dinh_nghia": (r"định nghĩa|giải thích từ ngữ|thuật ngữ",
        "Liệt kê tối đa 12 thuật ngữ được định nghĩa trong văn bản trên. Trả về JSON mảng, mỗi phần tử "
        "{\"thuat_ngu\": thuật ngữ, \"trich_dan\": câu định nghĩa trích NGUYÊN VĂN}. Luôn trả JSON mảng (có thể rỗng), không giải thích."),
    "han_muc": (r"hạn mức|số tiền bảo hiểm|quyền lợi",
        "Liệt kê tối đa 12 quyền lợi bảo hiểm kèm hạn mức có trong văn bản trên. Trả về JSON mảng, mỗi phần tử "
        "{\"quyen_loi\": tên quyền lợi, \"han_muc\": hạn mức ghi trong văn bản, \"trich_dan\": dòng/câu trích NGUYÊN VĂN chứa hạn mức}. "
        "Luôn trả JSON mảng (có thể rỗng), không giải thích."),
}
WINDOW_BEFORE = 1000


def window(doc: str, pattern: str) -> str:
    m = re.search(pattern, doc, flags=re.I)
    start = max(0, m.start() - WINDOW_BEFORE) if m else 0
    return doc[start:start + DOC_CHARS]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def parse_json(content: str):
    text = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def score(content: str, source: str) -> dict:
    data = parse_json(content)
    if not isinstance(data, list):
        return {"json_ok": False, "n_items": 0, "n_quotes": 0, "verbatim": 0, "quotes": []}
    src = norm(source)
    quotes = [norm(str(it.get("trich_dan", ""))) for it in data if isinstance(it, dict)]
    quotes = [q for q in quotes if len(q) >= MIN_QUOTE_CHARS]
    return {
        "json_ok": True,
        "n_items": len(data),
        "n_quotes": len(quotes),
        "verbatim": sum(q in src for q in quotes),
        "quotes": quotes,
    }


def call(key: str, prompt: str) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1500,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.loads(resp.read())


def run(tag: str) -> None:
    key = load_key()
    items = []
    for rel in DOCS:
        doc = (DOC_ROOT / rel).read_text(encoding="utf-8")
        for task, (pattern, instruction) in TASKS.items():
            source = window(doc, pattern)
            nonce = f"Mã phiên đo: {uuid.uuid4()}\n\n"
            data = call(key, nonce + source + "\n\n" + instruction)
            m = data.get("metrics") or {}
            content = data["choices"][0]["message"].get("content") or ""
            ttft = m.get("time_to_first_token_ms")
            items.append({
                "doc": rel, "task": task, "content": content,
                "prompt_tokens": data["usage"]["prompt_tokens"],
                "out_tokens": data["usage"]["completion_tokens"],
                "ttft_ms": ttft,
                "prefill_tps": data["usage"]["prompt_tokens"] / (ttft / 1000) if ttft else None,
                "finish": data["choices"][0].get("finish_reason"),
                **score(content, source),
            })
            print(f"{task:<10} {Path(rel).name[:40]:<42} json={items[-1]['json_ok']} "
                  f"trich {items[-1]['verbatim']}/{items[-1]['n_quotes']} ttft={ttft:.0f}ms", flush=True)
    out = REPO / "bench" / "results" / f"vi_quality_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tag": tag, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "items": items},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    summarize(items, tag)


def summarize(items: list, tag: str) -> None:
    nq = sum(i["n_quotes"] for i in items)
    vb = sum(i["verbatim"] for i in items)
    pf = [i["prefill_tps"] for i in items if i["prefill_tps"]]
    print(f"\n[{tag}] JSON hop le {sum(i['json_ok'] for i in items)}/{len(items)} | "
          f"trich dan nguyen van {vb}/{nq} ({vb / nq:.1%}) | "
          f"prefill lanh TB {sum(pf) / len(pf):.0f} tok/s | cat cut {sum(i['finish'] == 'length' for i in items)}")


def compare(a: str, b: str) -> None:
    load = lambda t: json.loads((REPO / "bench" / "results" / f"vi_quality_{t}.json").read_text(encoding="utf-8"))
    ra, rb = load(a), load(b)
    for tag, r in ((a, ra), (b, rb)):
        summarize(r["items"], tag)
    same = jac_sum = 0
    for x, y in zip(ra["items"], rb["items"]):
        same += x["content"] == y["content"]
        qa, qb = set(x["quotes"]), set(y["quotes"])
        jac_sum += len(qa & qb) / len(qa | qb) if qa | qb else 1.0
    n = len(ra["items"])
    print(f"\nGiong het tung chu: {same}/{n} | Trung trich dan (Jaccard TB): {jac_sum / n:.1%}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
