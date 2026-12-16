"""Chuẩn quản lý bằng chứng nghiệp vụ (Evidence) và định danh nguồn kiểm chứng cho Qwen3.8 offline.

Mỗi dữ kiện quan trọng trích từ hợp đồng, phụ lục, SĐBS, PDF, OCR hoặc Excel được gắn:
- Hợp đồng (contractId), phiên bản hợp đồng / tài liệu (contractVersion, documentVersion)
- Loại tài liệu (documentType), tên tệp (fileName), trang PDF (page) hoặc sheet + tọa độ ô Excel (sheet, cellRange)
- Phân biệt nguồn trích xuất (original | ocr | normalized | calculated | ai_conclusion | unverified_hypothesis)
- Trạng thái kiểm chứng (verified | needs_confirmation | contradictory | insufficient_data | not_found | access_denied | tool_error)
- Vân tay nguồn SHA-256 (sourceHash) phục vụ đối chiếu và invalidation cache.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import threading
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

EXTRACTION_METHODS = (
    "original",
    "ocr",
    "normalized",
    "calculated",
    "ai_conclusion",
    "unverified_hypothesis",
)

VERIFICATION_STATUSES = (
    "verified",
    "needs_confirmation",
    "contradictory",
    "insufficient_data",
    "not_found",
    "access_denied",
    "tool_error",
)

VERIFICATION_STATUS_VI: Dict[str, str] = {
    "verified": "Đã xác minh",
    "needs_confirmation": "Có căn cứ nhưng cần xác nhận",
    "contradictory": "Dữ liệu mâu thuẫn",
    "insufficient_data": "Chưa đủ dữ liệu",
    "not_found": "Không tìm thấy chứng từ",
    "access_denied": "Không có quyền truy cập",
    "tool_error": "Công cụ gặp lỗi",
}

_CONTRACT_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z]{2,6}(?:\.[A-Z0-9]{1,8}){2,5}\.HD\d+[A-Z0-9-]*|HD\d+)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_ENDORSEMENT_RE = re.compile(r"(?:^|[.\s_-])(E\d{1,5})(?:$|[.\s_-])", re.IGNORECASE)
_VERSION_RE = re.compile(r"(?:^|[.\s_-])(v\d+(?:\.\d+)?)(?:$|[.\s_-])", re.IGNORECASE)
_MD_HEADER_CONTRACT = re.compile(r"^[-*]\s*Hợp đồng\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_MD_HEADER_VERSION = re.compile(r"^[-*]\s*(?:Phiên bản|Version)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_MD_HEADER_SDBS = re.compile(r"^[-*]\s*(?:SĐBS|Đợt SĐBS|Endorsement)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_MD_HEADER_FILE = re.compile(r"^[-*]\s*(?:Tệp gốc|File gốc)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_MD_HEADER_DOC_ID = re.compile(r"^[-*]\s*Mã tài liệu\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_MD_HEADER_TYPE = re.compile(r"^[-*]\s*Loại\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_MD_HEADER_SOURCE = re.compile(r"^[-*]\s*Nguồn\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_EFFECTIVE_DATE_RE = re.compile(
    r"(?:hiệu lực(?:\s+từ)?|từ ngày|effective(?:\s+from)?)\s*[:\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4}|\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)


def fold_vi(text: Any) -> str:
    """Chuẩn hóa tiếng Việt không dấu, chữ thường, gộp khoảng trắng."""
    raw = str(text or "").replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", raw)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return " ".join(stripped.lower().split())


def sha256_file(path: Path) -> str:
    """Tính SHA-256 ngắn (16 ký tự hex) để đánh dấu phiên bản tệp nguồn & cache invalidation."""
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return ""


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()[:16]


@dataclass
class EvidenceItem:
    """Bản ghi bằng chứng nghiệp vụ chuẩn 17 trường (Mục 7)."""

    contractId: str = ""
    contractVersion: str = ""
    documentId: str = ""
    documentVersion: str = ""
    documentType: str = ""
    fileName: str = ""
    page: Optional[Any] = None
    sheet: Optional[str] = None
    cellRange: Optional[str] = None
    section: Optional[str] = None
    rawValue: Optional[Any] = None
    normalizedValue: Optional[Any] = None
    unit: Optional[str] = None
    effectiveDate: Optional[str] = None
    extractionMethod: str = "original"
    verificationStatus: str = "verified"
    sourceHash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def citation(self) -> str:
        """Chuỗi nguồn ngắn gọn để cán bộ đối chiếu trực tiếp (HĐ, phiên bản, trang PDF hoặc sheet/dòng/ô Excel)."""
        parts: List[str] = []
        if self.contractId:
            parts.append(f"HĐ {self.contractId}")
        ver = self.contractVersion or self.documentVersion
        if ver:
            parts.append(ver)
        if self.fileName:
            parts.append(self.fileName)
        if self.sheet:
            loc = f"sheet {self.sheet}"
            if self.cellRange:
                loc += f" · ô {self.cellRange}"
            parts.append(loc)
        elif self.page is not None and str(self.page).strip():
            parts.append(f"trang {self.page}")
        if self.section:
            parts.append(str(self.section))
        return " · ".join(parts) if parts else "(chưa rõ nguồn)"


@dataclass
class DocumentProvenance:
    contract_id: str = ""
    contract_version: str = ""
    document_id: str = ""
    document_version: str = ""
    document_type: str = "khac"
    file_name: str = ""
    effective_date: Optional[str] = None
    extraction_method: str = "original"
    source_hash: str = ""

    def make_evidence(
        self,
        *,
        page: Optional[Any] = None,
        sheet: Optional[str] = None,
        cell_range: Optional[str] = None,
        section: Optional[str] = None,
        raw_value: Optional[Any] = None,
        normalized_value: Optional[Any] = None,
        unit: Optional[str] = None,
        extraction_method: Optional[str] = None,
        verification_status: str = "verified",
    ) -> EvidenceItem:
        return EvidenceItem(
            contractId=self.contract_id,
            contractVersion=self.contract_version,
            documentId=self.document_id,
            documentVersion=self.document_version,
            documentType=self.document_type,
            fileName=self.file_name,
            page=page,
            sheet=sheet,
            cellRange=cell_range,
            section=section,
            rawValue=raw_value,
            normalizedValue=normalized_value,
            unit=unit,
            effectiveDate=self.effective_date,
            extractionMethod=extraction_method or self.extraction_method,
            verificationStatus=verification_status,
            sourceHash=self.source_hash,
        )


def classify_document_type(file_name: str, head_text: str = "") -> str:
    """Phân loại chứng từ nghiệp vụ từ tên tệp + nội dung đầu tệp (không fix cứng theo mã hợp đồng mẫu)."""
    ext = Path(file_name).suffix.lower()
    split_camel = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", file_name).replace("_", " ").replace("-", " ")
    fname = fold_vi(split_camel)
    head = fold_vi(head_text[:2500])

    if ext in (".eml", ".msg"):
        return "email_yeu_cau"
    if _ENDORSEMENT_RE.search(file_name) or any(
        k in fname for k in ("sdbs", "sua doi", "suadoi", "endorsement", "amendment")
    ):
        return "chung_tu_sdbs"
    if any(k in head[:600] for k in ("van ban sua doi", "sua doi bo sung", "endorsement", "addendum")):
        return "chung_tu_sdbs"
    if any(k in fname for k in ("phu luc", "phuluc", "appendix", "annex")) or re.search(r"\bpl\d*\b", fname):
        return "phu_luc_hop_dong"
    if any(k in head[:600] for k in ("phu luc", "appendix", "annex")):
        return "phu_luc_hop_dong"
    if any(k in fname for k in ("bang phi", "bangphi", "bieu phi", "bieuphi", "premium", "rate")):
        return "bang_tinh_phi"
    if any(k in fname for k in ("danh sach", "danhsach", "dstg", "active list", "roster", "ndbh", "insured")):
        return "danh_sach_ndbh"
    if any(k in fname for k in ("quy tac", "quytac", "wording", "policy wording")):
        return "quy_tac_bao_hiem"
    if any(k in fname for k in ("tai tuc", "taituc", "renewal")):
        return "hop_dong_tai_tuc"
    if any(k in fname for k in ("chao phi", "chaophi", "bao gia", "baogia", "quotation", "quote")):
        return "ban_chao_phi"
    if any(k in head[:600] for k in ("bang tinh phi", "bieu phi", "premium calculation", "premium schedule")):
        return "bang_tinh_phi"
    if any(k in head[:600] for k in ("quy tac bao hiem", "policy wording")):
        return "quy_tac_bao_hiem"
    if any(k in head[:600] for k in ("tai tuc", "renewal")):
        return "hop_dong_tai_tuc"
    if any(k in fname for k in ("hop dong", "hopdong", "hd goc", "contract", "policy")) or any(
        k in head[:600] for k in ("hop dong bao hiem", "insurance contract", "policy schedule")
    ):
        return "hop_dong_goc"
    if ext in (".xlsx", ".xlsm", ".xls", ".csv"):
        return "bang_tinh_excel"
    return "tai_lieu_khac"


def resolve_document_provenance(path: Path, text_head: str = "") -> DocumentProvenance:
    """Suy ra nguồn kiểm chứng chuẩn (hợp đồng, phiên bản, loại, ngày hiệu lực, SHA-256) cho một tệp."""
    head = text_head[:4000] if text_head else ""
    if not head and path.suffix.lower() in (".md", ".txt") and path.is_file():
        try:
            head = path.read_text(encoding="utf-8", errors="replace")[:4000]
        except OSError:
            head = ""

    contract_id = ""
    contract_version = ""
    document_id = ""
    document_version = ""
    file_name = path.name
    extraction_method = "original"
    effective_date: Optional[str] = None

    # 1. Đọc khối đầu tệp Markdown chuẩn KLAIM nếu có
    if head:
        if m := _MD_HEADER_CONTRACT.search(head):
            val = m.group(1).strip()
            if val and val != "—":
                contract_id = val
        if m := _MD_HEADER_FILE.search(head):
            val = m.group(1).strip()
            if val and val != "—":
                file_name = val
        if m := _MD_HEADER_DOC_ID.search(head):
            val = m.group(1).strip()
            if val and val != "—":
                document_id = val
        if m := _MD_HEADER_SDBS.search(head):
            val = m.group(1).strip()
            if val and val != "—":
                contract_version = f"SĐBS {val}" if not val.lower().startswith(("sđbs", "sdbs")) else val
        if m := _MD_HEADER_VERSION.search(head):
            val = m.group(1).strip()
            if val and val != "—":
                document_version = val
                if not contract_version:
                    contract_version = val
        if m := _MD_HEADER_SOURCE.search(head):
            if "ocr" in m.group(1).lower():
                extraction_method = "ocr"
        if m := _EFFECTIVE_DATE_RE.search(head):
            effective_date = m.group(1).strip()

    # 2. Đọc tệp mốc phiên bản .moc/<name>.json (quy ước KLAIM CLI)
    moc_path = path.parent / ".moc" / f"{path.name}.json"
    if moc_path.is_file():
        try:
            moc = json.loads(moc_path.read_text(encoding="utf-8"))
            ver = str(moc.get("version") or "").strip()
            if ver and not document_version:
                document_version = ver
        except (OSError, ValueError):
            pass

    # 3. Suy mã hợp đồng từ đường dẫn klaim_tai_lieu/<mã HĐ>/... hoặc tên tệp / đầu văn bản
    if not contract_id:
        parts = path.parts
        for idx, part in enumerate(parts):
            if part.lower() == "klaim_tai_lieu" and idx + 1 < len(parts):
                contract_id = parts[idx + 1]
                break
    if not contract_id:
        for candidate in (file_name, path.parent.name, head[:1200]):
            if m := _CONTRACT_RE.search(candidate or ""):
                contract_id = m.group(1)
                break

    # 4. Suy phiên bản từ tên tệp (.E1, _v2...) hoặc thời điểm sửa đổi tệp
    if not contract_version:
        if m := _ENDORSEMENT_RE.search(file_name):
            contract_version = f"SĐBS {m.group(1).upper()}"
        elif m := _VERSION_RE.search(file_name):
            contract_version = m.group(1)
    if not document_version:
        if m := _VERSION_RE.search(file_name):
            document_version = m.group(1)
        elif contract_version:
            document_version = contract_version
        else:
            try:
                mtime = dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
                document_version = f"bản tệp cục bộ ({mtime})"
            except OSError:
                document_version = "bản tệp cục bộ"
    if not contract_version:
        contract_version = document_version

    doc_type = classify_document_type(file_name, head)
    if not head and path.suffix.lower() == ".pdf":
        extraction_method = "original"

    return DocumentProvenance(
        contract_id=contract_id,
        contract_version=contract_version,
        document_id=document_id,
        document_version=document_version,
        document_type=doc_type,
        file_name=file_name,
        effective_date=effective_date,
        extraction_method=extraction_method,
        source_hash=sha256_file(path) if path.is_file() else sha256_text(head),
    )


class EvidenceLedger:
    """Sổ bằng chứng tập trung của một phiên/lượt điều tra — mọi tool đọc chứng từ đều ghi nhận vào đây."""

    def __init__(self) -> None:
        self._items: List[EvidenceItem] = []
        self._index: Dict[tuple, str] = {}
        self._lock = threading.RLock()

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._index.clear()

    def add(self, item: EvidenceItem) -> str:
        key = (
            item.contractId,
            item.contractVersion,
            item.fileName,
            str(item.page),
            str(item.sheet),
            str(item.cellRange),
            str(item.section),
            str(item.rawValue),
            item.verificationStatus,
        )
        with self._lock:
            existing = self._index.get(key)
            if existing is not None:
                return existing
            ref = f"E{len(self._items) + 1}"
            self._items.append(item)
            self._index[key] = ref
            return ref

    def add_dict(self, data: Dict[str, Any]) -> str:
        allowed = {f for f in EvidenceItem.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in allowed}
        return self.add(EvidenceItem(**filtered))

    def items(self) -> List[EvidenceItem]:
        with self._lock:
            return list(self._items)

    def to_dicts(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [{"ref": f"E{i + 1}", **item.to_dict(), "citation": item.citation()} for i, item in enumerate(self._items)]

    def citations(self) -> List[str]:
        with self._lock:
            seen: List[str] = []
            for i, item in enumerate(self._items):
                c = f"[E{i + 1}] {item.citation()}"
                if c not in seen:
                    seen.append(c)
            return seen
