"""Soak test Qwen 27B + OCR chay lien tuc, ghi nvidia-smi, token/s, loi (thay cho ECC vi RTX 3090 khong bao ECC).

    python bench/soak_vi_ocr.py <tag> [--hours 6] [--interval 10]

Ba luong chay song song:
  - chat : lap cac tac vu cua vi_bench (chat/code/extract/tom tat/tool), xen ke lan co/khong prefix cache;
  - ocr  : POST /ocr cua ocr_pro (endpoint KLAIM dung) voi trang tieng Viet tong hop, co dap an;
  - gpu  : nvidia-smi moi --interval giay -> gpu.csv (nhiet do, cong suat, xung, VRAM, throttle).
Dung som: tao tep STOP trong thu muc ket qua. Tu dung neu GPU >= 93C lien tiep 3 mau.
Ket qua: bench/results/soak_<tag>/ (gpu.csv, qwen.jsonl, ocr.jsonl, errors.log, summary.md, summary.json).
summary.md duoc lam moi moi 15 phut, nen luc nao cung co the doc so lieu den thoi diem do.
"""
import argparse
import csv
import difflib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vi_bench  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OCR_ENV = Path(r"d:\projects\ocr_pro\.env")
OCR_URL = os.getenv("OCR_PRO_URL", "http://127.0.0.1:8005")
QWEN_CONTAINER = "qwen38-27b-rtx3090-single-1"
OCR_CONTAINER = "ocr_pro_api"

PAGE_COUNT = 20
OCR_TIMEOUT_S = 600
ERROR_BACKOFF_S = 5
SUMMARY_EVERY_S = 900
OVERHEAT_C = 93
OVERHEAT_SAMPLES = 3
GPU_FIELDS = ["temperature.gpu", "power.draw", "clocks.sm", "clocks.mem", "memory.used",
              "utilization.gpu", "utilization.memory", "fan.speed", "clocks_throttle_reasons.active",
              "pcie.link.gen.current", "ecc.errors.corrected.volatile.total",
              "ecc.errors.uncorrected.volatile.total"]
# Bit throttle dang quan tam (0x1 idle, 0x2 app clock la binh thuong)
THROTTLE_BITS = {0x4: "power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake"}
LOG_ERROR_RE = re.compile(r"Traceback|CUDA error|Xid|illegal memory|out of memory|OutOfMemory|EngineDead|\bERROR\b")

NAMES = ["Nguyễn Văn An", "Trần Thị Bích Ngọc", "Lê Hoàng Phúc", "Phạm Thị Thu Hà", "Võ Quốc Đạt",
         "Đặng Thùy Linh", "Bùi Minh Tuấn", "Hồ Thị Mỹ Duyên"]
PLACES = ["Bệnh viện Chợ Rẫy", "Bệnh viện Bạch Mai", "Phòng khám Đa khoa Quốc tế Vinmec",
          "Bệnh viện Đại học Y Dược", "Bệnh viện Hữu nghị Việt Đức"]


class Soak:
    def __init__(self, tag: str, hours: float, interval: int):
        self.out = REPO / "bench" / "results" / f"soak_{tag}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.start = time.time()
        self.deadline = self.start + hours * 3600
        self.interval = interval
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.stop_reason = "het gio"

    def append(self, name: str, rec: dict) -> None:
        with self.lock, open(self.out / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def error(self, source: str, msg: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} [{source}] {msg}"
        with self.lock, open(self.out / "errors.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def should_stop(self) -> bool:
        if (self.out / "STOP").exists():
            self.halt("tep STOP")
        if time.time() >= self.deadline:
            self.stop.set()
        return self.stop.is_set()

    def halt(self, reason: str) -> None:
        if not self.stop.is_set():
            self.stop_reason = reason
            self.stop.set()


# ---------------------------------------------------------------- GPU
def sample_gpu() -> dict | None:
    cmd = ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None
    return dict(zip(GPU_FIELDS, [v.strip() for v in out.split(",")]))


def gpu_worker(s: Soak) -> None:
    hot = 0
    with open(s.out / "gpu.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time"] + GPU_FIELDS)
        while not s.should_stop():
            row = sample_gpu()
            if row is None:
                s.error("gpu", "nvidia-smi khong tra du lieu")
            else:
                w.writerow([f"{datetime.now():%H:%M:%S}"] + [row[k] for k in GPU_FIELDS])
                f.flush()
                hot = hot + 1 if _num(row["temperature.gpu"], 0) >= OVERHEAT_C else 0
                if hot >= OVERHEAT_SAMPLES:
                    s.halt(f"GPU >= {OVERHEAT_C}C lien tiep {OVERHEAT_SAMPLES} mau")
            s.stop.wait(s.interval)


def _num(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------- Qwen chat
def chat_worker(s: Soak) -> None:
    key = vi_bench.load_key()
    doc = Path(vi_bench.DEFAULT_DOC).read_text(encoding="utf-8")
    jobs = [(t["name"], p, t["max_tokens"], t.get("tools"))
            for t in vi_bench.build_tasks(doc) for p in t["prompts"]]
    n = 0
    while not s.should_stop():
        name, prompt, max_tokens, tools = jobs[n % len(jobs)]
        cold = (n // len(jobs)) % 2 == 1  # nonce o dau prompt -> khong trung prefix cache, buoc prefill that
        if cold:
            prompt = f"[Mã yêu cầu {uuid.uuid4().hex[:8]}] " + prompt
        n += 1
        rec = {"t": round(time.time() - s.start), "task": name, "cold": cold}
        try:
            rec.update(vi_bench.call(key, prompt, max_tokens, tools), ok=True)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            rec.update(ok=False, error=repr(e)[:300])
            s.error("chat", f"{name}: {e!r}")
            s.append("qwen.jsonl", rec)
            s.stop.wait(ERROR_BACKOFF_S)
            continue
        s.append("qwen.jsonl", rec)


# ---------------------------------------------------------------- OCR
def make_pages(pages_dir: Path) -> list[dict]:
    spec_path = pages_dir / "spec.json"
    if spec_path.exists():
        return json.loads(spec_path.read_text(encoding="utf-8"))
    pages_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261002)
    spec = []
    for i in range(PAGE_COUNT):
        lines = [
            f"HỢP ĐỒNG BẢO HIỂM SỐ BH-2026-{rng.randint(100000, 999999)}",
            f"Người được bảo hiểm: {rng.choice(NAMES)}",
            f"Ngày sinh: {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1960, 2005)}",
            f"Số CCCD: {rng.randint(10**11, 10**12 - 1)}",
            f"Điều {rng.randint(1, 30)}. Quyền lợi nội trú tối đa {rng.randint(10, 900) * 1000000:,} đồng một năm.".replace(",", "."),
            f"Chi phí khám chữa bệnh tại {rng.choice(PLACES)} được bảo lãnh viện phí.",
            f"Hạn mức ngoại trú mỗi lần khám là {rng.randint(1, 20) * 500000:,} đồng.".replace(",", "."),
            f"Thời gian chờ đối với bệnh có sẵn là {rng.choice([90, 180, 365])} ngày.",
            f"Phí bảo hiểm năm đầu: {rng.randint(2, 60) * 1000000:,} đồng.".replace(",", "."),
            "Các trường hợp loại trừ được quy định tại Điều 5 của Quy tắc bảo hiểm.",
            f"Ngày hiệu lực: {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026",
        ]
        spec.append({"file": str(pages_dir / f"page_{i:02d}.png"), "lines": lines})
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-File", str(Path(__file__).with_name("soak_render_pages.ps1")),
                    "-Spec", str(spec_path)], check=True, timeout=180)
    return spec


def load_ocr_key() -> str:
    for line in OCR_ENV.read_text(encoding="utf-8").splitlines():
        if line.startswith("OCR_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit(f"Thieu OCR_API_KEY trong {OCR_ENV}")


def post_ocr(key: str, png: Path) -> dict:
    boundary = uuid.uuid4().hex
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{png.name}"\r\n'
            "Content-Type: image/png\r\n\r\n").encode()
    body = head + png.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{OCR_URL}/ocr", data=body, headers={
        "X-API-Key": key, "Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=OCR_TIMEOUT_S) as resp:
        return json.loads(resp.read())


def _norm(text: str) -> str:
    text = re.sub(r"---\s*Trang\s*\d+\s*---", " ", text)
    return " ".join(text.split())


def ocr_worker(s: Soak, spec: list[dict]) -> None:
    key = load_ocr_key()
    rng = random.Random(7)
    while not s.should_stop():
        page = rng.choice(spec)
        truth = _norm("\n".join(page["lines"]))
        rec = {"t": round(time.time() - s.start), "page": Path(page["file"]).name}
        t0 = time.time()
        try:
            data = post_ocr(key, Path(page["file"]))
            text = _norm(data.get("full_text", ""))
            rec.update(ok=True, wall_s=round(time.time() - t0, 2),
                       accuracy=round(difflib.SequenceMatcher(None, truth, text).ratio(), 4),
                       chars=len(text))
        except (urllib.error.URLError, OSError, ValueError) as e:
            rec.update(ok=False, wall_s=round(time.time() - t0, 2), error=repr(e)[:300])
            s.error("ocr", f"{rec['page']}: {e!r}")
            s.append("ocr.jsonl", rec)
            s.stop.wait(ERROR_BACKOFF_S)
            continue
        s.append("ocr.jsonl", rec)


# ---------------------------------------------------------------- Tom tat
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def stats(xs: list[float]) -> str:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return "-"
    p = lambda q: xs[min(len(xs) - 1, int(q * len(xs)))]
    return f"min {xs[0]:.1f} / tb {statistics.mean(xs):.1f} / p95 {p(0.95):.1f} / max {xs[-1]:.1f}"


def drift(rows: list[dict], field: str) -> str:
    vals = [r[field] for r in rows if r.get("ok") and r.get(field) is not None]
    if len(vals) < 8:
        return "chua du mau"
    q = len(vals) // 4
    a, b = statistics.mean(vals[:q]), statistics.mean(vals[-q:])
    return f"quy dau {a:.2f} -> quy cuoi {b:.2f} ({(b - a) / a * 100:+.1f}%)"


def gpu_section(out: Path) -> list[str]:
    path = out / "gpu.csv"
    if not path.exists():
        return ["(chua co gpu.csv)"]
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    col = lambda k: [_num(r[k]) for r in rows if _num(r[k]) is not None]
    thr = {name: 0 for name in THROTTLE_BITS.values()}
    for r in rows:
        mask = int(r["clocks_throttle_reasons.active"], 16)
        for bit, name in THROTTLE_BITS.items():
            thr[name] += bool(mask & bit)
    ecc = sorted({r["ecc.errors.corrected.volatile.total"] for r in rows} | {r["ecc.errors.uncorrected.volatile.total"] for r in rows})
    return [f"- So mau: {len(rows)}",
            f"- Nhiet do GPU (C): {stats(col('temperature.gpu'))}",
            f"- Cong suat (W): {stats(col('power.draw'))}",
            f"- Xung SM (MHz): {stats(col('clocks.sm'))}; xung VRAM: {stats(col('clocks.mem'))}",
            f"- VRAM dung (MiB): {stats(col('memory.used'))}",
            f"- Tai GPU (%): {stats(col('utilization.gpu'))}; quat (%): {stats(col('fan.speed'))}",
            f"- So mau bi giam xung: {thr}",
            f"- ECC (nvidia-smi): {ecc} -> N/A nghia la card khong ho tro bao ECC"]


def qwen_section(out: Path) -> list[str]:
    rows = read_jsonl(out / "qwen.jsonl")
    ok = [r for r in rows if r["ok"]]
    lines = [f"- Yeu cau: {len(rows)}, loi: {len(rows) - len(ok)}",
             f"- Decode tok/s: {stats([r.get('decode_tps') for r in ok])}; xu huong {drift(rows, 'decode_tps')}",
             f"- Do dai chap nhan MTP: {stats([r.get('accept_len') for r in ok])}"]
    for task in sorted({r['task'] for r in ok}):
        t = [r for r in ok if r["task"] == task]
        lines.append(f"  - {task}: n={len(t)}, tok/s {stats([r.get('decode_tps') for r in t])}, "
                     f"TTFT ms {stats([r.get('ttft_ms') for r in t])}")
    return lines


def ocr_section(out: Path) -> list[str]:
    rows = read_jsonl(out / "ocr.jsonl")
    ok = [r for r in rows if r["ok"]]
    return [f"- Yeu cau: {len(rows)}, loi: {len(rows) - len(ok)}",
            f"- Thoi gian/trang (s): {stats([r['wall_s'] for r in ok])}; xu huong {drift(rows, 'wall_s')}",
            f"- Do giong dap an (0-1): {stats([r['accuracy'] * 100 for r in ok])} (x100); xu huong {drift(rows, 'accuracy')}"]


def windows_gpu_events(since: float) -> list[str]:
    stamp = datetime.fromtimestamp(since).strftime("%Y-%m-%dT%H:%M:%S")
    ps = ("Get-WinEvent -FilterHashtable @{LogName='System';ProviderName='nvlddmkm','Display';"
          f"StartTime=[datetime]'{stamp}'}} -ErrorAction SilentlyContinue | "
          "ForEach-Object { '{0:HH:mm:ss} id={1} {2}' -f $_.TimeCreated,$_.Id,(($_.Message -split \"`n\")[0]) }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ["(khong doc duoc Event Log)"]
    return [x for x in out.splitlines() if x.strip()]


def container_log_errors(name: str, since: float) -> tuple[int, list[str], str]:
    since_iso = datetime.utcfromtimestamp(since).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        logs = subprocess.run(["docker", "logs", "--since", since_iso, name], capture_output=True, text=True,
                              timeout=120, errors="replace")
        info = subprocess.run(["docker", "inspect", "-f", "{{.State.Status}} restarts={{.RestartCount}} started={{.State.StartedAt}}", name],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return 0, [], "(khong doc duoc docker)"
    hits = [x[:200] for x in (logs.stdout + logs.stderr).splitlines() if LOG_ERROR_RE.search(x)]
    return len(hits), hits[:5], info


def build_summary(s: Soak, final: bool = False) -> None:
    elapsed = (time.time() - s.start) / 3600
    parts = [f"# Soak test Qwen 27B + OCR — {'KET THUC' if final else 'dang chay'} ({elapsed:.2f} h)",
             f"Bat dau {datetime.fromtimestamp(s.start):%Y-%m-%d %H:%M}; ket thuc do: {s.stop_reason if final else '-'}", "",
             "## GPU (nvidia-smi)", *gpu_section(s.out), "", "## Qwen (chat tieng Viet)", *qwen_section(s.out),
             "", "## OCR (POST /ocr)", *ocr_section(s.out), "", "## Loi phan cung / driver (thay cho ECC)"]
    events = windows_gpu_events(s.start)
    parts.append(f"- Event Log nvlddmkm/Display (Xid, TDR): {len(events)} su kien")
    parts += [f"  - {e}" for e in events[:10]]
    for name in (QWEN_CONTAINER, OCR_CONTAINER):
        n, sample, info = container_log_errors(name, s.start)
        parts.append(f"- {name}: {info}; dong log nghi loi: {n}")
        parts += [f"  - {x}" for x in sample]
    errs = (s.out / "errors.log")
    parts.append(f"- Loi cua chinh script test: {len(errs.read_text(encoding='utf-8').splitlines()) if errs.exists() else 0} (xem errors.log)")
    (s.out / "summary.md").write_text("\n".join(parts) + "\n", encoding="utf-8")


def summary_worker(s: Soak) -> None:
    while not s.stop.wait(SUMMARY_EVERY_S):
        try:
            build_summary(s)
        except Exception as e:  # tom tat khong duoc lam chet bai test
            s.error("summary", repr(e))


# ---------------------------------------------------------------- Main
def preflight() -> None:
    for url in (vi_bench.URL.rsplit("/v1/", 1)[0] + "/health", f"{OCR_URL}/health"):
        try:
            urllib.request.urlopen(url, timeout=15).read()
        except (urllib.error.URLError, OSError) as e:
            raise SystemExit(f"Dich vu chua san sang: {url}: {e}")
    if sample_gpu() is None:
        raise SystemExit("nvidia-smi khong chay duoc")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--interval", type=int, default=10)
    args = ap.parse_args()

    preflight()
    s = Soak(args.tag, args.hours, args.interval)
    spec = make_pages(s.out / "pages")
    print(f"Soak '{args.tag}' {args.hours} h -> {s.out}", flush=True)
    workers = [threading.Thread(target=fn, args=a, daemon=True) for fn, a in
               ((gpu_worker, (s,)), (chat_worker, (s,)), (ocr_worker, (s, spec)), (summary_worker, (s,)))]
    for t in workers:
        t.start()
    try:
        while not s.should_stop():
            s.stop.wait(5)
    except KeyboardInterrupt:
        s.halt("Ctrl+C")
    for t in workers:
        t.join(timeout=OCR_TIMEOUT_S)
    build_summary(s, final=True)
    print(f"Xong ({s.stop_reason}). Bao cao: {s.out / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
