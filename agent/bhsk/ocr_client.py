"""HTTP client for local Visssoft OCR Pro (:8005) with caching & batch assembly."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

DEFAULT_OCR_URL = "http://127.0.0.1:8005"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
TEXT_EXTENSIONS = {".md", ".markdown", ".txt"}


def _resolve_ocr_api_key(explicit_key: Optional[str] = None) -> str:
    """Resolve ocr_pro X-API-Key from argument, environment, or local .env files."""
    if explicit_key:
        return explicit_key.strip()
    for env_name in ("OCR_PRO_API_KEY", "OCR_API_KEY"):
        val = os.getenv(env_name, "").strip()
        if val:
            return val

    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / ".env",
        Path(r"d:\projects\ocr_pro\.env"),
    ]
    for env_path in candidates:
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("OCR_API_KEY="):
                    return line.split("=", 1)[1].strip()
    return ""


def _parse_page_spec_count(pages: Optional[str], total_pages: int) -> List[int]:
    """Expand a 1-based page spec string such as '1-6,15-17' into sorted page numbers."""
    if not pages or not pages.strip():
        return list(range(1, total_pages + 1))
    selected: set[int] = set()
    for part in pages.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\d+)\s*-\s*(\d+)$", part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            for p in range(max(1, lo), min(total_pages, hi) + 1):
                selected.add(p)
        elif part.isdigit():
            p = int(part)
            if 1 <= p <= total_pages:
                selected.add(p)
    return sorted(selected)


def _ranges_from_pages(page_nums: List[int], batch_size: int) -> List[Tuple[int, int, str]]:
    """Group page numbers into contiguous chunks sized <= batch_size for /ocr requests."""
    if not page_nums:
        return []
    ranges: List[Tuple[int, int, str]] = []
    # Split into contiguous runs first, then slice each run by batch_size
    runs: List[List[int]] = []
    for p in page_nums:
        if not runs or p != runs[-1][-1] + 1:
            runs.append([p])
        else:
            runs[-1].append(p)
    for run in runs:
        for i in range(0, len(run), batch_size):
            chunk = run[i : i + batch_size]
            lo, hi = chunk[0], chunk[-1]
            spec = str(lo) if lo == hi else f"{lo}-{hi}"
            ranges.append((lo, hi, spec))
    return ranges


def _wrap_markdown_as_ocr_payload(file_path: Path, text: str) -> Dict[str, Any]:
    """Wrap pre-extracted markdown/text files into ocr_pro-compatible page structure."""
    page_splits = re.split(r"<!--\s*Page\s+(\d+)[^>]*-->", text)
    pages: List[Dict[str, Any]] = []
    if len(page_splits) >= 3:
        leading = page_splits[0].strip()
        idx = 1
        while idx + 1 < len(page_splits):
            pno = int(page_splits[idx])
            body = page_splits[idx + 1].strip()
            if idx == 1 and leading:
                body = f"{leading}\n\n{body}".strip()
            pages.append({
                "page_number": pno,
                "source": "markdown_input",
                "markdown": body,
                "text": body,
                "document": None,
                "tables": [],
            })
            idx += 2
    else:
        pages.append({
            "page_number": 1,
            "source": "markdown_input",
            "markdown": text,
            "text": text,
            "document": None,
            "tables": [],
        })

    return {
        "schema_version": "bhsk.markdown_input/1",
        "source_path": str(file_path),
        "source_type": "markdown",
        "total_pages": len(pages),
        "markdown": text,
        "full_text": text,
        "pages": pages,
        "review": [],
        "review_count": 0,
        "coverage_check": {
            "raw_char_count": len(re.sub(r"\s+", "", text)),
            "block_char_count": len(re.sub(r"\s+", "", text)),
            "noise_char_count": 0,
            "unassigned_char_count": 0,
            "coverage_ratio": 1.0,
        },
        "outline": {"schema": "ocr_pro.outline/1", "version": 1, "preamble": {"text": ""}, "sections": []},
    }


class BhskOcrClient:
    """Wrapper around local Visssoft OCR Pro REST API with automatic PDF batch assembly."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 300,
    ):
        self.base_url = (base_url or os.getenv("OCR_PRO_URL") or DEFAULT_OCR_URL).rstrip("/")
        self.api_key = _resolve_ocr_api_key(api_key)
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        return {"X-API-Key": self.api_key} if self.api_key else {}

    def health(self) -> Dict[str, Any]:
        """Verify that local ocr_pro service is healthy and ready."""
        resp = requests.get(f"{self.base_url}/health", timeout=10)
        resp.raise_for_status()
        return resp.json()

    def ocr_slice(
        self,
        file_path: Path,
        file_bytes: bytes,
        pages: Optional[str] = None,
        dpi: int = 200,
        use_vlm: bool = True,
        fix_caps: bool = True,
        table_extract: bool = True,
    ) -> Dict[str, Any]:
        """Call POST /ocr for an image, single PDF, or page slice."""
        data: Dict[str, Any] = {
            "dpi": str(dpi),
            "use_vlm": "true" if use_vlm else "false",
            "fix_caps": "true" if fix_caps else "false",
            "table_extract": "true" if table_extract else "false",
        }
        if pages:
            data["pages"] = pages
        ext = file_path.suffix.lower()
        mime = "application/pdf" if ext == ".pdf" else "application/octet-stream"
        resp = requests.post(
            f"{self.base_url}/ocr",
            headers=self._headers(),
            files={"file": (file_path.name, file_bytes, mime)},
            data=data,
            timeout=self.timeout,
        )
        if resp.status_code == 401:
            raise RuntimeError("ocr_pro trả về 401 Unauthorized — kiểm tra OCR_PRO_API_KEY hoặc d:\\projects\\ocr_pro\\.env")
        resp.raise_for_status()
        return resp.json()

    def assemble_pages(
        self,
        pages: List[Dict[str, Any]],
        source_path: Path,
        total_pages: Optional[int],
        sha256: str,
        dpi: int,
    ) -> Dict[str, Any]:
        """Combine page batches via POST /ocr/assemble into unified ocr_pro.document/1.1 output."""
        resp = requests.post(
            f"{self.base_url}/ocr/assemble",
            headers=self._headers(),
            json={
                "pages": pages,
                "total_pages": total_pages,
                "source_path": str(source_path),
                "dpi": dpi,
                "sha256": sha256,
            },
            timeout=max(120, self.timeout),
        )
        resp.raise_for_status()
        return resp.json()

    def load_or_ocr(
        self,
        file_path: str | Path,
        pages: Optional[str] = None,
        dpi: int = 200,
        batch_size: int = 10,
        use_vlm: bool = True,
        fix_caps: bool = True,
        table_extract: bool = True,
        cache_dir: Optional[str | Path] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Load pre-OCR JSON/MD or run ocr_pro (automatically batching large PDFs)."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp hợp đồng: {path}")

        ext = path.suffix.lower()
        if ext == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
                payload = payload["result"]
            return payload, {"ingest_mode": "cached_ocr_json", "source_path": str(path)}

        if ext in TEXT_EXTENSIONS:
            text = path.read_text(encoding="utf-8", errors="replace")
            return _wrap_markdown_as_ocr_payload(path, text), {
                "ingest_mode": "markdown_text",
                "source_path": str(path),
            }

        raw_bytes = path.read_bytes()
        file_sha = hashlib.sha256(raw_bytes).hexdigest()

        cache_root: Optional[Path] = None
        if cache_dir is not None:
            cache_root = Path(cache_dir) / f"{path.stem[:40]}_{file_sha[:10]}"
            cache_root.mkdir(parents=True, exist_ok=True)
            pages_key = re.sub(r"[^0-9A-Za-z_-]+", "_", pages or "all")
            assembled_cache = cache_root / f"assembled_{pages_key}_dpi{dpi}.json"
            if assembled_cache.is_file():
                cached = json.loads(assembled_cache.read_text(encoding="utf-8"))
                return cached, {
                    "ingest_mode": "ocr_pro_cache_hit",
                    "source_path": str(path),
                    "cache_file": str(assembled_cache),
                    "sha256": file_sha,
                }
        else:
            assembled_cache = None

        if ext in IMAGE_EXTENSIONS:
            res = self.ocr_slice(
                path, raw_bytes, pages=None, dpi=dpi,
                use_vlm=use_vlm, fix_caps=fix_caps, table_extract=table_extract,
            )
            if assembled_cache:
                assembled_cache.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            return res, {"ingest_mode": "ocr_pro_image", "source_path": str(path), "sha256": file_sha}

        if ext != ".pdf":
            raise ValueError(f"Định dạng không hỗ trợ ({ext}); hỗ trợ .pdf, ảnh OCR, .json (ocr_pro), hoặc .md/.txt.")

        import fitz

        with fitz.open(str(path)) as pdf:
            pdf_total_pages = len(pdf)

        selected_pages = _parse_page_spec_count(pages, pdf_total_pages)
        if not selected_pages:
            raise ValueError(f"Phạm vi trang '{pages}' không hợp lệ (PDF có {pdf_total_pages} trang).")

        ranges = _ranges_from_pages(selected_pages, max(1, batch_size))
        if len(ranges) == 1:
            lo, hi, spec = ranges[0]
            page_arg = pages if pages else (None if len(selected_pages) == pdf_total_pages else spec)
            res = self.ocr_slice(
                path, raw_bytes, pages=page_arg, dpi=dpi,
                use_vlm=use_vlm, fix_caps=fix_caps, table_extract=table_extract,
            )
            if assembled_cache:
                assembled_cache.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            return res, {
                "ingest_mode": "ocr_pro_single",
                "source_path": str(path),
                "pdf_total_pages": pdf_total_pages,
                "processed_pages": len(selected_pages),
                "sha256": file_sha,
            }

        all_pages: List[Dict[str, Any]] = []
        for lo, hi, spec in ranges:
            batch_cache = (cache_root / f"batch_{lo:03d}_{hi:03d}_dpi{dpi}.json") if cache_root else None
            if batch_cache and batch_cache.is_file():
                part = json.loads(batch_cache.read_text(encoding="utf-8"))
            else:
                part = self.ocr_slice(
                    path, raw_bytes, pages=spec, dpi=dpi,
                    use_vlm=use_vlm, fix_caps=fix_caps, table_extract=table_extract,
                )
                if batch_cache:
                    batch_cache.write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
            all_pages.extend(part.get("pages") or [])

        expected_total = (
            len(selected_pages)
            if (pages and selected_pages == list(range(1, len(selected_pages) + 1)))
            else (None if pages else pdf_total_pages)
        )
        assembled = self.assemble_pages(
            pages=all_pages,
            source_path=path,
            total_pages=expected_total,
            sha256=file_sha,
            dpi=dpi,
        )
        if assembled_cache:
            assembled_cache.write_text(json.dumps(assembled, ensure_ascii=False), encoding="utf-8")

        return assembled, {
            "ingest_mode": "ocr_pro_batched_assemble",
            "source_path": str(path),
            "pdf_total_pages": pdf_total_pages,
            "processed_pages": len(selected_pages),
            "batches": len(ranges),
            "sha256": file_sha,
        }
