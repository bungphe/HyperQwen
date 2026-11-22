"""Perplexity tieng Viet tren van ban BHSK that, dung prompt_logprobs cua vLLM (khong can model BF16 de doi chieu).

    python bench/vi_ppl.py run <tag>          # luu bench/results/vi_ppl_<tag>.json
    python bench/vi_ppl.py compare <a> <b>    # so cap tung token (cung tokenizer, cung van ban)

Moi chunk la mot doan van ban co dinh -> hai cau hinh/ban luong tu hoa khac nhau cho ra cung day token,
nen hieu so NLL theo cap token co do tin cay cao hon so sanh PPL tong. Bao rieng NLL cua token co dau
tieng Viet va token chu so (cho thay luong tu hoa co lam hong dau/so khong). Co them doan tieng Anh doi chung.
"""
import json
import math
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vi_bench import MODEL, REPO, URL, load_key  # noqa: E402
from vi_quality import DOC_ROOT, DOCS  # noqa: E402

BASE = URL.rsplit("/chat/completions", 1)[0]
CHUNK_CHARS = 6000
CHUNK_STARTS = (0.0, 0.35, 0.7)  # vi tri tuong doi trong tai lieu
MIN_DOC_CHARS = CHUNK_CHARS
DIACRITIC_RE = re.compile("[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)
DIGIT_RE = re.compile(r"\d")
ENGLISH_CONTROL = (
    "Health insurance is a type of coverage that pays for medical and surgical expenses incurred by the insured. "
    "Depending on the policy, the insurer may reimburse the insured after payment or settle directly with the hospital. "
    "Common exclusions include pre-existing conditions during the waiting period, cosmetic surgery, and injuries "
    "sustained while committing a crime. Premiums are usually determined by age, the sum insured, and the risk class "
    "assigned at underwriting. A claim must be filed with the original invoice, the discharge summary, and the "
    "claim form within the period stated in the policy terms."
)


def chunks() -> list[tuple[str, str]]:
    out = []
    for rel in DOCS:
        doc = (DOC_ROOT / rel).read_text(encoding="utf-8")
        for frac in CHUNK_STARTS:
            start = int(max(0, len(doc) - CHUNK_CHARS) * frac)
            out.append((f"{Path(rel).stem[:40]}@{frac}", doc[start:start + CHUNK_CHARS]))
    out.append(("english_control", ENGLISH_CONTROL))
    return out


def prompt_nll(key: str, text: str) -> list[tuple[str, float]]:
    body = {"model": MODEL, "prompt": text, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}
    req = urllib.request.Request(BASE + "/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as resp:
        entries = json.loads(resp.read())["choices"][0]["prompt_logprobs"]
    tokens = []
    for entry in entries[1:]:  # phan tu dau (khong co ngu canh) la None
        info = next(iter(entry.values()))
        tokens.append((info.get("decoded_token", ""), -info["logprob"]))
    return tokens


def group_nll(tokens: list[tuple[str, float]]) -> dict:
    pick = lambda pred: [nll for tok, nll in tokens if pred(tok)]
    mean = lambda xs: statistics.mean(xs) if xs else None
    return {"n": len(tokens), "nll": mean([n for _, n in tokens]),
            "nll_diacritic": mean(pick(lambda t: DIACRITIC_RE.search(t))),
            "nll_digit": mean(pick(lambda t: DIGIT_RE.search(t)))}


def run(tag: str) -> None:
    key = load_key()
    items = []
    for name, text in chunks():
        tokens = prompt_nll(key, text)
        items.append({"name": name, "tokens": [t for t, _ in tokens],
                      "nll": [round(n, 5) for _, n in tokens], "stats": group_nll(tokens)})
        stats = items[-1]["stats"]
        print(f"{name:<48} n={stats['n']:>5} ppl={math.exp(stats['nll']):.3f}", flush=True)
    out = REPO / "bench" / "results" / f"vi_ppl_{tag}.json"
    out.write_text(json.dumps({"tag": tag, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "items": items},
                              ensure_ascii=False), encoding="utf-8")
    summarize(items, tag)


def pooled(items: list[dict]) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    vi = [(t, n) for it in items if it["name"] != "english_control" for t, n in zip(it["tokens"], it["nll"])]
    en = [(t, n) for it in items if it["name"] == "english_control" for t, n in zip(it["tokens"], it["nll"])]
    return vi, en


def summarize(items: list[dict], tag: str) -> None:
    vi, en = pooled(items)
    g = group_nll(vi)
    fmt = lambda v: "-" if v is None else f"{v:.4f}"
    print(f"\n[{tag}] tieng Viet: {g['n']} token | NLL {fmt(g['nll'])} (PPL {math.exp(g['nll']):.3f}) | "
          f"token co dau NLL {fmt(g['nll_diacritic'])} | token so NLL {fmt(g['nll_digit'])} | "
          f"tieng Anh NLL {fmt(group_nll(en)['nll'])}")


def paired(a: list[tuple[str, float]], b: list[tuple[str, float]], pred) -> str:
    diffs = [nb - na for (ta, na), (tb, nb) in zip(a, b) if ta == tb and pred(ta)]
    if len(diffs) < 2:
        return "-"
    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
    return f"{statistics.mean(diffs):+.4f} +/- {1.96 * se:.4f} (n={len(diffs)})"


def compare(tag_a: str, tag_b: str) -> None:
    load = lambda t: json.loads((REPO / "bench" / "results" / f"vi_ppl_{t}.json").read_text(encoding="utf-8"))["items"]
    ia, ib = load(tag_a), load(tag_b)
    for tag, items in ((tag_a, ia), (tag_b, ib)):
        summarize(items, tag)
    (va, ea), (vb, eb) = pooled(ia), pooled(ib)
    print(f"\nHieu NLL ({tag_b} - {tag_a}), am = {tag_b} tot hon; khoang tin cay 95% theo cap token:")
    print(f"  tieng Viet, moi token : {paired(va, vb, lambda t: True)}")
    print(f"  tieng Viet, token dau : {paired(va, vb, lambda t: DIACRITIC_RE.search(t))}")
    print(f"  tieng Viet, token so  : {paired(va, vb, lambda t: DIGIT_RE.search(t))}")
    print(f"  tieng Anh (doi chung) : {paired(ea, eb, lambda t: True)}")
    print("  (cap token lien tiep tu tuong quan nen khoang tin cay thuc te rong hon, nhan ~2-3 lan)")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
