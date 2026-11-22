"""Thu nghiem pipeline khoi phuc dau tieng Viet: tu dien viet tat -> kiem tra -> thu lai -> bo phieu.

    python bench/vi_restore_pipeline.py run <tag> [--test-n 120] [--workers 2]

Bon bien the xep chong (cung cau, cung lan goi mo hinh), de thay moi lop dong gop bao nhieu:
  A  goc      : mot luot theo lo 5 cau, T=0
  B  +tu dien : A + sua chu viet tat hoa theo tu dien dung tu tai lieu BHSK (khong tinh chinh cac cau dang cham)
  C  +thu lai : B + kiem tra (bo dau dau ra phai tra ve dung dau vao, ty le dau du lon) -> cau loi chay lai tung cau
  D  +bo phieu: B + ung vien (lo T=0, cau le T=0, cau le T=0.7 x2) chi giu ung vien hop le, lay da so
Rang buoc kiem tra la "bo dau(dau ra) == dau vao": loai moi ket qua thay/them/bot tu hoac chep nguyen khong dau.
Tap dev = 40 cau cua vi_text_quality; tap test = cau khac hoan toan lay tu TOAN BO tai lieu BHSK.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import random
import re
import sys
import threading
import time
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vi_text_quality as tq  # noqa: E402
from vi_bench import REPO, load_key  # noqa: E402
from vi_quality import DOC_ROOT  # noqa: E402

BATCH = 5
TEST_SEED = 20261004
MIN_DIACRITIC_RATIO = 0.15
MIN_ABBREV_COUNT = 2
MIN_ABBREV_SHARE = 0.9
SAMPLE_TEMP = 0.7
N_SAMPLES = 2
LONG_BUDGETS = (1200, 3000)  # ky tu ngu canh quanh cau dich
MAX_CONTEXT_LINE = 400
LONG_MAX_TOKENS = 4000
TOKEN_RE = re.compile(r"[^\W\d_]+")
# Quy uoc dau thanh cu/moi (tuy/tuỳ, hoa/hòa...) khong tinh la loi
TONE_CANON = {a + b: c + d for a, b, c, d in (
    ("o", "à", "ò", "a"), ("o", "á", "ó", "a"), ("o", "ả", "ỏ", "a"), ("o", "ã", "õ", "a"), ("o", "ạ", "ọ", "a"),
    ("o", "è", "ò", "e"), ("o", "é", "ó", "e"), ("o", "ẻ", "ỏ", "e"), ("o", "ẽ", "õ", "e"), ("o", "ẹ", "ọ", "e"),
    ("u", "ỳ", "ù", "y"), ("u", "ý", "ú", "y"), ("u", "ỷ", "ủ", "y"), ("u", "ỹ", "ũ", "y"), ("u", "ỵ", "ụ", "y"))}


def canon(text: str) -> str:
    text = tq.norm(text)
    for old, new in TONE_CANON.items():
        text = text.replace(old, new).replace(old.upper(), new.upper())
    return text


def build_abbrev_dict(lines_by_file: list[list[str]], exclude: set[str]) -> dict[str, str]:
    """Chu viet hoa co dau -> khong dau => co dau, chi giu muc khong mo ho; bo cac dong dang cham."""
    accented = collections.defaultdict(collections.Counter)
    plain = collections.Counter()
    for lines in lines_by_file:
        for raw in lines:
            if tq.norm(raw) in exclude:
                continue
            for tok in TOKEN_RE.findall(raw):
                if len(tok) < 2 or not tok.isupper():
                    continue
                key = tq.strip_diacritics(tok)
                if tok == key:
                    plain[key] += 1
                else:
                    accented[key][tok] += 1
    out = {}
    for key, counts in accented.items():
        tok, n = counts.most_common(1)[0]
        if n >= MIN_ABBREV_COUNT and n / sum(counts.values()) >= MIN_ABBREV_SHARE and n >= plain[key]:
            out[key] = tok
    return out


def apply_abbrev(text: str, mapping: dict[str, str]) -> str:
    def fix(m: re.Match) -> str:
        tok = m.group(0)
        return mapping.get(tok, tok) if len(tok) >= 2 and tok.isupper() else tok
    return TOKEN_RE.sub(fix, text)


def is_valid(source_plain: str, answer: str) -> bool:
    answer = tq.norm(answer)
    if not answer or canon(tq.strip_diacritics(answer)) != canon(source_plain):
        return False
    letters = [c for c in answer if c.isalpha()]
    marked = sum(bool(tq.DIACRITIC_RE.match(c)) for c in letters)
    return bool(letters) and marked / len(letters) >= MIN_DIACRITIC_RATIO


def majority(candidates: list[str]) -> str | None:
    if not candidates:
        return None
    counts = collections.Counter(canon(c) for c in candidates)
    best = max(counts.values())
    return next(c for c in candidates if counts[canon(c)] == best)  # hoa phieu -> uu tien ung vien dung truoc


class Model:
    def __init__(self, key: str):
        self.key, self.cache, self.lock, self.errors = key, {}, threading.Lock(), 0

    def ask(self, prompt: str, temp: float = 0.0, sample: int = 0, max_tokens: int = 0) -> str:
        cache_key = (prompt, temp, sample, max_tokens)
        with self.lock:
            if cache_key in self.cache:
                return self.cache[cache_key]
        ns = argparse.Namespace(system="", temp=temp, top_p=0.8 if temp else 1.0, top_k=20 if temp else 0,
                                thinking=False, max_tokens=max_tokens)
        try:
            out = tq.chat(self.key, prompt, ns)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            print(f"  [loi goi mo hinh] {e!r}", file=sys.stderr)
            out = ""
            with self.lock:
                self.errors += 1
            return out  # khong luu cache de lan sau con co the thu lai
        with self.lock:
            self.cache[cache_key] = out
        return out


def batch_prompt(plains: list[str]) -> str:
    numbered = "\n".join(f"{n + 1}. {s}" for n, s in enumerate(plains))
    return ("Các câu tiếng Việt sau đã bị mất dấu. Khôi phục đầy đủ dấu thanh và dấu mũ cho từng câu, giữ nguyên "
            f"số, chữ viết tắt và mọi ký tự khác. Chỉ trả về JSON mảng gồm đúng {len(plains)} chuỗi theo thứ tự, "
            "không giải thích.\n\n" + numbered)


def single_prompt(plain: str) -> str:
    return ("Câu tiếng Việt sau đã bị mất dấu. Khôi phục đầy đủ dấu thanh và dấu mũ, kể cả chữ viết tắt viết hoa. "
            "Không thêm, bớt hoặc thay từ. Chỉ trả về đúng một câu đã khôi phục, không giải thích.\n\n" + plain)


def violation_note(plain: str, answer: str, limit: int = 3) -> str:
    """Neu ro tu nao bi doi/them/bot de nhac mo hinh giu dung tu goc."""
    import difflib
    src, got = plain.split(), tq.strip_diacritics(answer).split()
    ops = [(" ".join(src[i1:i2]), " ".join(got[j1:j2]))
           for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, src, got).get_opcodes() if tag != "equal"]
    if not ops:
        return "Bản trước chưa khôi phục dấu; hãy khôi phục đầy đủ dấu."
    return " ".join(f"Bản trước đã đổi \"{a}\" thành \"{b}\"; phải giữ đúng từ gốc \"{a}\", chỉ thêm dấu." for a, b in ops[:limit])


def clean_single(text: str) -> str:
    line = next((x for x in text.strip().splitlines() if x.strip() and not x.strip().startswith("```")), "")
    return tq.norm(line.strip().strip('"').strip("`"))


def locate(files: list[list[str]], truths: list[str]) -> list[tuple[int, int]]:
    """Vi tri (tai lieu, dong) dau tien cua tung cau trong tai lieu goc."""
    where = {}
    for fi, lines in enumerate(files):
        for li, line in enumerate(lines):
            where.setdefault(line, (fi, li))
    return [where[t] for t in truths]


def context_window(lines: list[str], idx: int, budget: int) -> tuple[list[str], int]:
    """Cac dong lien tiep quanh dong dich, mo rong luan phien len/xuong den khi het ngan sach ky tu."""
    keep = lambda j: lines[j].strip() and len(lines[j]) <= MAX_CONTEXT_LINE
    lo = hi = idx
    used = len(lines[idx])
    while True:
        grew = False
        for step in (-1, 1):
            j = (lo if step < 0 else hi) + step
            while 0 <= j < len(lines) and not keep(j):
                j += step
            if 0 <= j < len(lines) and used + len(lines[j]) <= budget:
                used += len(lines[j])
                lo, hi, grew = (j, hi, True) if step < 0 else (lo, j, True)
        if not grew:
            break
    window = [k for k in range(lo, hi + 1) if k == idx or keep(k)]
    return [lines[k] for k in window], window.index(idx)


def long_prompt(plains: list[str]) -> str:
    body = "\n".join(f"[{n + 1}] {s}" for n, s in enumerate(plains))
    return ("Đoạn văn bản tiếng Việt sau (trích từ tài liệu bảo hiểm sức khỏe) đã bị mất dấu. Khôi phục đầy đủ dấu "
            "thanh và dấu mũ, dựa vào ngữ cảnh của cả đoạn để chọn từ đúng nghĩa, kể cả chữ viết tắt viết hoa. "
            "Giữ nguyên số thứ tự [n] ở đầu mỗi dòng, mỗi dòng vào tương ứng đúng một dòng ra, không thêm, bớt hoặc "
            "thay từ, không giải thích.\n\n" + body)


def parse_numbered(text: str) -> dict[int, str]:
    out = {}
    for line in text.splitlines():
        m = re.match(r"^\s*\[(\d+)\]\s?(.*)$", line)
        if m:
            out[int(m.group(1))] = tq.norm(m.group(2))
    return out


def restore_in_context(model: Model, files, locs, truths, budget: int, workers: int) -> list[str]:
    def one(i: int) -> str:
        fi, li = locs[i]
        window, pos = context_window(files[fi], li, budget)
        plains = [tq.strip_diacritics(x) for x in window]
        reply = parse_numbered(model.ask(long_prompt(plains), max_tokens=LONG_MAX_TOKENS))
        return reply.get(pos + 1, "")

    with cf.ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, range(len(truths))))


def restore_batches(model: Model, plains: list[str], workers: int) -> list[str]:
    groups = [plains[i:i + BATCH] for i in range(0, len(plains), BATCH)]

    def one(group: list[str]) -> list[str]:
        reply = tq.parse_list(model.ask(batch_prompt(group)))
        return [tq.norm(str(reply[n])) if n < len(reply) else "" for n in range(len(group))]

    with cf.ThreadPoolExecutor(workers) as pool:
        return [x for part in pool.map(one, groups) for x in part]


def run_variants(model: Model, truths: list[str], mapping: dict[str, str], workers: int) -> dict:
    plains = [tq.strip_diacritics(t) for t in truths]
    a = restore_batches(model, plains, workers)
    b = [apply_abbrev(x, mapping) for x in a]

    def singles(i: int, samples: int) -> list[str]:
        cands = [apply_abbrev(clean_single(model.ask(single_prompt(plains[i]))), mapping)]
        cands += [apply_abbrev(clean_single(model.ask(single_prompt(plains[i]), SAMPLE_TEMP, k + 1)), mapping)
                  for k in range(samples)]
        return cands

    def retry(i: int) -> str:  # C: chi chay lai khi cau hien tai khong hop le
        if is_valid(plains[i], b[i]):
            return b[i]
        for cand in singles(i, N_SAMPLES):
            if is_valid(plains[i], cand):
                return cand
        return b[i]

    def vote(i: int) -> str:  # D: luon tao du ung vien roi lay da so trong so hop le
        cands = [b[i]] + singles(i, N_SAMPLES)
        return majority([c for c in cands if is_valid(plains[i], c)]) or b[i]

    def feedback(i: int) -> str:  # C2: cau khong hop le -> chay lai kem ghi chu tu nao bi doi
        if is_valid(plains[i], b[i]):
            return b[i]
        prompt = single_prompt(plains[i]) + "\n\n" + violation_note(plains[i], b[i])
        cand = apply_abbrev(clean_single(model.ask(prompt)), mapping)
        return cand if is_valid(plains[i], cand) else b[i]

    n = range(len(truths))
    with cf.ThreadPoolExecutor(workers) as pool:
        c = list(pool.map(retry, n))
        c2 = list(pool.map(feedback, n))
        d = list(pool.map(vote, n))
        sources = list(pool.map(lambda i: singles(i, N_SAMPLES), n))  # cache -> khong goi them
    invalid = sum(not is_valid(p, x) for p, x in zip(plains, b))
    return {"A_goc": a, "B_tu_dien": b, "C_thu_lai": c, "C2_phan_hoi": c2, "D_bo_phieu": d,
            "S_don_T0": [x[0] for x in sources], "S_mau1": [x[1] for x in sources], "S_mau2": [x[2] for x in sources],
            "batch_invalid_after_dict": invalid}


def score(truths: list[str], answers: list[str]) -> dict:
    import difflib
    exact = matched = total = 0
    per = []
    for t, a in zip(truths, answers):
        ct, ca = canon(t), canon(a)
        hit = ct == ca
        m = sum(x.size for x in difflib.SequenceMatcher(None, ct.split(), ca.split()).get_matching_blocks())
        exact += hit
        matched += m
        total += len(ct.split())
        per.append(hit)
    return {"exact": exact / len(truths), "word_acc": matched / total, "hits": per}


def evaluate(name: str, truths: list[str], res: dict) -> None:
    variants = [k for k in res if k != "batch_invalid_after_dict"]
    scores = {k: score(truths, res[k]) for k in variants}
    print(f"\n== {name} (n={len(truths)}), lo/cau khong hop le sau tu dien: {res['batch_invalid_after_dict']}")
    base = scores["A_goc"]["hits"]
    for k in variants:
        s = scores[k]
        fixed = sum(h and not b for h, b in zip(s["hits"], base))
        broke = sum(b and not h for h, b in zip(s["hits"], base))
        print(f"  {k:<12} dung ca cau {s['exact']:6.1%} | dung tu {s['word_acc']:6.1%} | so voi A: +{fixed} sua dung, -{broke} lam hong")


def eval_sets(test_n: int) -> tuple[list[str], list[str], list[list[str]]]:
    files = []
    for path in sorted(DOC_ROOT.rglob("*.md")):
        try:
            files.append([tq.norm(x) for x in path.read_text(encoding="utf-8").splitlines() if "---" not in x])
        except (OSError, UnicodeDecodeError) as e:
            print(f"  bo qua {path.name}: {e!r}", file=sys.stderr)
    dev = tq.pick(tq.load_lines())[0]
    pool = [s for s in tq.sentence_pool([x for lines in files for x in lines]) if s not in set(dev)]
    test = random.Random(TEST_SEED).sample(pool, min(test_n, len(pool)))
    return dev, test, files


def run(args: argparse.Namespace) -> None:
    dev, test, files = eval_sets(args.test_n)
    mapping = build_abbrev_dict(files, set(dev) | set(test))
    print(f"Tu dien viet tat: {len(mapping)} muc (vd {list(mapping.items())[:6]})")
    model = Model(load_key())
    started = time.time()
    out = {"tag": args.tag, "dict_size": len(mapping), "sets": {}}
    for name, truths in (("dev", dev), ("test", test)):
        res = run_variants(model, truths, mapping, args.workers)
        evaluate(name, truths, res)
        out["sets"][name] = {"truths": truths, **res}
    out["model_errors"], out["seconds"], out["calls"] = model.errors, round(time.time() - started), len(model.cache)
    path = REPO / "bench" / "results" / f"vi_restore_{args.tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{out['calls']} lan goi mo hinh, {out['model_errors']} loi, {out['seconds']} s -> {path.name}")


def run_long(args: argparse.Namespace) -> None:
    """Khoi phuc dau KEM NGU CANH (doan van lien mach quanh cau dich); so cap voi A/B da do o lan `run <base>`."""
    base = json.loads((REPO / "bench" / "results" / f"vi_restore_{args.base}.json").read_text(encoding="utf-8"))
    dev, test, files = eval_sets(args.test_n)
    if base["sets"]["dev"]["truths"] != dev or base["sets"]["test"]["truths"] != test:
        raise SystemExit("Tap cau khac voi lan chay goc: dung cung --test-n va cung tai lieu")
    mapping = build_abbrev_dict(files, set(dev) | set(test))
    model = Model(load_key())
    started = time.time()
    out = {"tag": args.tag, "base": args.base, "sets": {}}
    for name, truths in (("dev", dev), ("test", test)):
        locs = locate(files, truths)
        res = {k: base["sets"][name][k] for k in ("A_goc", "B_tu_dien")}
        res["batch_invalid_after_dict"] = base["sets"][name]["batch_invalid_after_dict"]
        plains = [tq.strip_diacritics(t) for t in truths]
        for budget in LONG_BUDGETS:
            raw = restore_in_context(model, files, locs, truths, budget, args.workers)
            fixed = [apply_abbrev(x, mapping) for x in raw]
            res[f"L{budget}"] = fixed
            res[f"L{budget}+fb"] = [x if is_valid(p, x) else b for x, p, b in zip(fixed, plains, res["B_tu_dien"])]
            res[f"L{budget}_loi"] = sum(not is_valid(p, x) for x, p in zip(fixed, plains))
        evaluate_long(name, truths, res)
        out["sets"][name] = {"truths": truths, **res}
    out["model_errors"], out["seconds"], out["calls"] = model.errors, round(time.time() - started), len(model.cache)
    path = REPO / "bench" / "results" / f"vi_restore_{args.tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{out['calls']} lan goi mo hinh, {out['model_errors']} loi, {out['seconds']} s -> {path.name}")


def evaluate_long(name: str, truths: list[str], res: dict) -> None:
    variants = [k for k in res if not k.endswith("_loi") and k != "batch_invalid_after_dict"]
    scores = {k: score(truths, res[k]) for k in variants}
    print(f"\n== {name} (n={len(truths)}); ung vien khong hop le: " +
          ", ".join(f"{k[:-4]}={v}" for k, v in res.items() if k.endswith("_loi")))
    for ref in ("A_goc", "B_tu_dien"):
        print(f"  [so voi {ref}]")
        for k in variants:
            s, base = scores[k], scores[ref]["hits"]
            fixed = sum(h and not b for h, b in zip(s["hits"], base))
            broke = sum(b and not h for h, b in zip(s["hits"], base))
            print(f"    {k:<12} dung ca cau {s['exact']:6.1%} | dung tu {s['word_acc']:6.1%} | +{fixed} sua dung, -{broke} lam hong")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("tag")
    r.add_argument("--test-n", type=int, default=120)
    r.add_argument("--workers", type=int, default=2)
    rl = sub.add_parser("run-long")
    rl.add_argument("tag")
    rl.add_argument("--base", default="v1", help="ten lan `run` goc de lay dap an A/B")
    rl.add_argument("--test-n", type=int, default=120)
    rl.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    run(args) if args.cmd == "run" else run_long(args)
