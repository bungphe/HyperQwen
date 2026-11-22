"""Do chat luong tieng Viet co dap an: khoi phuc dau va chep dung so tien, tren cau lay tu van ban BHSK that.

    python bench/vi_text_quality.py run <tag> [--thinking] [--temp 0] [--top-p 1] [--top-k 0] [--system "<tien to>"]
    python bench/vi_text_quality.py compare <a> <b>

Dung de so cac don bay KHONG can khoi dong lai Qwen: bat/tat thinking, tham so lay mau, loi dan trong prompt.
Bai 1 (dau): bo dau cau goc, yeu cau khoi phuc, cham trung khop ca cau va ty le tu dung.
Bai 2 (so): liet ke moi so tien trong doan van, cham so tien dung/thieu/thua (giu nguyen dau cham ngan).
Cau chon co dinh (seed) nen cac lan chay so sanh duoc voi nhau.
"""
import argparse
import difflib
import json
import random
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vi_bench import MODEL, REPO, URL, load_key  # noqa: E402
from vi_quality import DOC_ROOT, DOCS  # noqa: E402

N_SENTENCES = 40
BATCH = 5
N_AMOUNT_LINES = 30
SENTENCE_LEN = (60, 220)
MIN_DIACRITICS = 8
SEED = 20261003
AMOUNT_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?![\d,]|\.\d)")  # khong nhat phan thap phan cua so khac
DIACRITIC_RE = re.compile("[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)
THINK_MAX_TOKENS = 6000
PLAIN_MAX_TOKENS = 1500


def strip_diacritics(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def load_lines() -> list[str]:
    lines = []
    for rel in DOCS:
        for raw in (DOC_ROOT / rel).read_text(encoding="utf-8").splitlines():
            line = norm(raw)
            if "---" not in line:
                lines.append(line)
    return lines


def sentence_pool(lines: list[str]) -> list[str]:
    ok = lambda s: ("|" not in s and SENTENCE_LEN[0] <= len(s) <= SENTENCE_LEN[1]
                    and len(DIACRITIC_RE.findall(s)) >= MIN_DIACRITICS)
    return sorted({s for s in lines if ok(s)})


def pick(lines: list[str], holdout: bool = False) -> tuple[list[str], list[str]]:
    """Tap dev (seed co dinh) de chinh prompt; holdout = 40 cau/dong khac hoan toan de kiem chung, tranh hoc vet."""
    rng = random.Random(SEED)
    sentences = sentence_pool(lines)
    amount_lines = sorted({s for s in lines if AMOUNT_RE.search(s) and len(s) <= 300})
    dev = (rng.sample(sentences, N_SENTENCES), rng.sample(amount_lines, min(N_AMOUNT_LINES, len(amount_lines))))
    if not holdout:
        return dev
    rng = random.Random(SEED + 1)
    rest_s = [x for x in sentences if x not in dev[0]]
    rest_a = [x for x in amount_lines if x not in dev[1]]
    return rng.sample(rest_s, N_SENTENCES), rng.sample(rest_a, min(N_AMOUNT_LINES, len(rest_a)))


def chat(key: str, prompt: str, args: argparse.Namespace) -> str:
    messages = ([{"role": "system", "content": args.system}] if args.system else []) + [{"role": "user", "content": prompt}]
    body = {"model": MODEL, "messages": messages, "temperature": args.temp, "top_p": args.top_p,
            "max_tokens": args.max_tokens or (THINK_MAX_TOKENS if args.thinking else PLAIN_MAX_TOKENS),
            "chat_template_kwargs": {"enable_thinking": args.thinking}}
    if args.top_k:
        body["top_k"] = args.top_k
    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as resp:
        content = json.loads(resp.read())["choices"][0]["message"].get("content") or ""
    return content.split("</think>")[-1]


def parse_list(content: str) -> list:
    text = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):  # mo hinh hay boc mang trong mot khoa: {"sentences": [...]}
        data = next((v for v in data.values() if isinstance(v, list)), [])
    return data if isinstance(data, list) else []


def run_diacritics(key: str, sentences: list[str], args) -> dict:
    exact = words_ok = words_all = parsed = 0
    for i in range(0, len(sentences), BATCH):
        batch = sentences[i:i + BATCH]
        numbered = "\n".join(f"{n + 1}. {strip_diacritics(s)}" for n, s in enumerate(batch))
        reply = parse_list(chat(key, (
            "Các câu tiếng Việt sau đã bị mất dấu. Khôi phục đầy đủ dấu thanh và dấu mũ cho từng câu, giữ nguyên "
            "số, chữ viết tắt và mọi ký tự khác. Chỉ trả về JSON mảng gồm đúng " + str(len(batch)) +
            " chuỗi theo thứ tự, không giải thích.\n\n" + numbered), args))
        for n, truth in enumerate(batch):
            answer = norm(str(reply[n])) if n < len(reply) else ""
            parsed += bool(answer)
            exact += answer == truth
            t, a = truth.split(), answer.split()
            matched = sum(b.size for b in difflib.SequenceMatcher(None, t, a).get_matching_blocks())
            words_ok += matched
            words_all += len(t)
    n = len(sentences)
    return {"exact": exact / n, "word_acc": words_ok / words_all, "answered": parsed / n, "n": n}


def run_amounts(key: str, lines: list[str], args) -> dict:
    tp = fp = fn = exact = 0
    for line in lines:
        truth = sorted(set(AMOUNT_RE.findall(line)))
        reply = parse_list(chat(key, (
            "Liệt kê MỌI số tiền có dấu chấm ngăn cách hàng nghìn trong đoạn văn sau, giữ nguyên định dạng từng chữ số. "
            "Chỉ trả về JSON mảng chuỗi, không giải thích.\n\n" + line), args))
        got = sorted({str(x).strip() for x in reply if AMOUNT_RE.fullmatch(str(x).strip())})  # bo dang 3,150,000
        hit = len(set(truth) & set(got))
        tp += hit
        fn += len(set(truth) - set(got))
        fp += len(set(got) - set(truth))
        exact += truth == got
    n = len(lines)
    return {"exact": exact / n, "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "n": n}


def run(args) -> None:
    key = load_key()
    sentences, amount_lines = pick(load_lines(), args.holdout)
    started = time.time()
    result = {"tag": args.tag, "params": {k: v for k, v in vars(args).items() if k not in ("cmd", "tag")},
              "diacritics": run_diacritics(key, sentences, args), "amounts": None if args.only_diacritics else run_amounts(key, amount_lines, argparse.Namespace(**{**vars(args), "system": ""})),  # loi dan chi ap cho bai dau: dung cho bai so se lam mo hinh tra {"error"}
              "seconds": round(time.time() - started)}
    out = REPO / "bench" / "results" / f"vi_text_{args.tag}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    show(result)


def show(r: dict) -> None:
    d, a = r["diacritics"], r["amounts"]
    amounts = (f"so tien: dung het {a['exact']:.1%}, chinh xac {a['precision']:.1%}, day du {a['recall']:.1%} (n={a['n']})"
               if a else "so tien: bo qua")
    print(f"[{r['tag']}] dau: dung ca cau {d['exact']:.1%}, tu dung {d['word_acc']:.1%}, tra loi {d['answered']:.0%} (n={d['n']}) | "
          f"{amounts} | {r['seconds']} s")


def compare(tag_a: str, tag_b: str) -> None:
    for tag in (tag_a, tag_b):
        r = json.loads((REPO / "bench" / "results" / f"vi_text_{tag}.json").read_text(encoding="utf-8"))
        show(r)
        print(f"    tham so: {r['params']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("tag")
    r.add_argument("--thinking", action="store_true")
    r.add_argument("--temp", type=float, default=0.0)
    r.add_argument("--top-p", type=float, default=1.0)
    r.add_argument("--top-k", type=int, default=0)
    r.add_argument("--system", default="")
    r.add_argument("--system-file", default="", help="doc loi dan he thong tu tep UTF-8")
    r.add_argument("--holdout", action="store_true")
    r.add_argument("--max-tokens", type=int, default=0, help="ghi de nguong token dau ra (thinking can nhieu hon)")
    r.add_argument("--only-diacritics", action="store_true", help="bo bai so tien (thinking cham, bai so da 100%%)")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    if getattr(args, "system_file", ""):
        args.system = Path(args.system_file).read_text(encoding="utf-8").strip()
    run(args) if args.cmd == "run" else compare(args.a, args.b)


if __name__ == "__main__":
    main()
