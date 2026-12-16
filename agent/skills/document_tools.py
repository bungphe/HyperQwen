"""Công cụ tìm kiếm chứng từ, quản lý phiên bản, đọc PDF/Word/Email và kiểm tra/gọi OCR mục tiêu cho Qwen3.8 offline (Mục 5.1 & 5.2).

Kế thừa BhskOcrClient + preprocess_ocr_result hiện có (không nhân đôi bộ OCR).
Mọi kết quả đều gắn chuẩn Evidence (hợp đồng, phiên bản, trang PDF hoặc sheet/dòng/ô Excel, sourceHash) và kiểm soát phạm vi thư mục.
"""

from __future__ import annotations

import email
import email.policy
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..evidence import DocumentProvenance, fold_vi, resolve_document_provenance
from ..tools import RISK_READ, Tool, tool
from .excel_tools import _WorkbookHandle

SUPPORTED_DOC_SUFFIXES = {".pdf", ".docx", ".xlsx", ".xlsm", ".xls", ".md", ".txt", ".csv", ".tsv", ".eml", ".msg", ".json"}
SKIP_DIRS = {".git", "models", "__pycache__", ".venv", ".cache", "node_modules", ".moc", ".klaim"}

_PAGE_MARKER_RE = re.compile(
    r"^(?:---\s*Trang\s+(\d+)\s*---|#+\s*Trang\s+(\d+)|<!--\s*(?:trang|page)\s+(\d+)[^>]*-->)\s*$",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s+.+|(?:PHẦN|Phần|CHƯƠNG|Chương|CHAPTER|PHỤ LỤC|Phụ lục|APPENDIX|ANNEX|ĐIỀU|Điều|ARTICLE|MỤC|Mục)\s+(?:[IVXLC]+|\d+|[A-Z])\b.*)",
    re.IGNORECASE,
)
_MIXED_BROKEN_WORD = re.compile(r"[^\W\d_]+\d+[^\W\d_]+")
_ARTICLE_REF_RE = re.compile(r"(?:Điều|ĐIỀU|Article)\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_SECRET_FILE_RE = re.compile(r"^\.env(\..+)?$", re.IGNORECASE)


def _is_secret_file(path: Path) -> bool:
    return bool(_SECRET_FILE_RE.match(path.name))


def _guard_path(raw_path: str, allowed_roots: Optional[Sequence[Path]] = None, *, must_exist: bool = True) -> Path:
    raw = str(raw_path or "").strip()
    if not raw:
        raise ValueError("Cần truyền đường dẫn.")
    if raw.startswith(("\\\\", "//")) or "\\\\?\\" in raw:
        raise PermissionError("Không cho phép truy cập đường dẫn mạng.")
    candidate = Path(raw).expanduser()
    if allowed_roots:
        roots = [Path(r).expanduser().resolve() for r in allowed_roots]
        target = (roots[0] / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        if not any(target.is_relative_to(r) for r in roots):
            raise PermissionError(f"Đường dẫn '{target.name}' nằm ngoài phạm vi hợp đồng/thư mục được phép.")
    else:
        target = candidate.resolve()
    if _is_secret_file(target):
        raise PermissionError(f"Không cho phép đọc tệp bí mật '{target.name}'.")
    if must_exist and not target.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn: {raw_path}")
    return target


def _iter_docs(root: Path) -> List[Path]:
    if root.is_file():
        return [] if _is_secret_file(root) else [root]
    out: List[Path] = []
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        if any(p in SKIP_DIRS for p in item.relative_to(root).parts):
            continue
        if _is_secret_file(item):
            continue
        if item.suffix.lower() in SUPPORTED_DOC_SUFFIXES:
            out.append(item)
    return out


def _read_text_with_pages(path: Path) -> Tuple[str, str, int]:
    """Trả (text_with_page_markers, extraction_method, page_count)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages, 1):
            pages.append(f"## Trang {idx}\n{(page.extract_text() or '').strip()}")
        return "\n\n".join(pages), "original", len(reader.pages)

    if suffix == ".docx":
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        doc = docx.Document(str(path))
        parts: List[str] = []
        for child in doc.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                txt = Paragraph(child, doc).text.strip()
                if txt:
                    parts.append(txt)
            elif tag == "tbl":
                parts.append("")
                for row in Table(child, doc).rows:
                    cells = [" ".join(c.text.split()).replace("|", "\\|") for c in row.cells]
                    parts.append("| " + " | ".join(cells) + " |")
                parts.append("")
        return "\n".join(parts), "original", 1

    if suffix == ".eml":
        msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
        headers = [f"{k}: {msg.get(k, '')}" for k in ("From", "To", "Cc", "Date", "Subject") if msg.get(k)]
        body_part = msg.get_body(preferencelist=("plain", "html"))
        body = ""
        if body_part is not None:
            try:
                body = str(body_part.get_content() or "")
            except Exception:
                body = (body_part.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
            if body_part.get_content_type() == "text/html":
                body = re.sub(r"<[^>]+>", " ", body)
                body = re.sub(r"\s+", " ", body).strip()
        atts = [att.get_filename() or "attachment" for att in msg.iter_attachments()]
        text = "\n".join(headers + [f"Attachments: {', '.join(atts) if atts else 'none'}", "", body])
        return text, "original", 1

    if suffix in (".md", ".txt", ".csv", ".tsv", ".json"):
        raw = path.read_bytes().decode("utf-8-sig", errors="replace").replace("\r\n", "\n")
        pages_found = _extract_page_numbers(raw.splitlines())
        method = "ocr" if ("ocr" in raw[:800].lower() and suffix == ".md") else "original"
        return raw, method, len(pages_found) if pages_found else 1

    raise ValueError(f"Định dạng '{suffix}' hãy đọc bằng nhóm công cụ chuyên biệt (vd Excel tools cho .xlsx/.xls).")


def _extract_page_numbers(lines: List[str]) -> List[int]:
    pages: List[int] = []
    for line in lines:
        m = _PAGE_MARKER_RE.match(line.strip())
        if m:
            pno = int(next(g for g in m.groups() if g))
            if pno not in pages:
                pages.append(pno)
    return sorted(pages)


def _page_map(lines: List[str]) -> List[Optional[int]]:
    pmap: List[Optional[int]] = [None] * (len(lines) + 1)
    current: Optional[int] = None
    for idx, line in enumerate(lines, 1):
        m = _PAGE_MARKER_RE.match(line.strip())
        if m:
            current = int(next(g for g in m.groups() if g))
        pmap[idx] = current
    return pmap


def _format_page_range(pages: List[int]) -> Optional[str]:
    if not pages:
        return None
    s = sorted(set(pages))
    return str(s[0]) if len(s) == 1 else f"{s[0]}–{s[-1]}"


def _make_ev(prov: DocumentProvenance, **kwargs: Any) -> Dict[str, Any]:
    ev = prov.make_evidence(**kwargs)
    return {**ev.to_dict(), "citation": ev.citation()}


def build_document_tools(allowed_roots: Optional[Sequence[Path]] = None) -> List[Tool]:
    """Khởi tạo bộ công cụ 5.1 (tìm kiếm/quản lý chứng từ & email) và 5.2 (PDF/Word/bảng/OCR mục tiêu)."""

    # ---------------- 5.1 Tìm kiếm & quản lý chứng từ ----------------
    @tool(
        name="list_contract_documents",
        description="Liệt kê và tự phân loại toàn bộ chứng từ trong thư mục hồ sơ (HĐ gốc, HĐ tái tục, Phụ lục, SĐBS, Bảng tính phí Excel, Danh sách NĐBH, Quy tắc, Email), kèm mã hợp đồng, phiên bản, số trang/sheet và sourceHash.",
        category="discovery",
        risk=RISK_READ,
        parallel=True,
    )
    def list_contract_documents(root_dir: str = ".") -> Dict[str, Any]:
        """Quét và phân loại toàn bộ chứng từ trong phạm vi thư mục hồ sơ.
        root_dir: Thư mục hồ sơ cần liệt kê
        """
        base = _guard_path(root_dir, allowed_roots)
        docs = _iter_docs(base)
        items = []
        contracts_seen: Dict[str, int] = {}
        for p in docs[:120]:
            prov = resolve_document_provenance(p)
            if prov.contract_id:
                contracts_seen[prov.contract_id] = contracts_seen.get(prov.contract_id, 0) + 1
            extra: Dict[str, Any] = {}
            if p.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
                try:
                    with _WorkbookHandle(p) as wb:
                        extra["sheets"] = wb.sheet_names
                except Exception as exc:
                    extra["read_warning"] = str(exc)[:120]
            elif p.suffix.lower() == ".pdf":
                try:
                    from pypdf import PdfReader
                    extra["pdf_pages"] = len(PdfReader(str(p)).pages)
                except Exception:
                    pass
            elif p.suffix.lower() in (".md", ".txt"):
                try:
                    txt = p.read_text(encoding="utf-8", errors="replace")
                    pnums = _extract_page_numbers(txt.splitlines())
                    if pnums:
                        extra["pdf_pages"] = len(pnums)
                except OSError:
                    pass

            rel = p.relative_to(base).as_posix() if base.is_dir() else p.name
            items.append({
                "path": str(p),
                "relative_path": rel,
                "fileName": prov.file_name,
                "contractId": prov.contract_id,
                "contractVersion": prov.contract_version,
                "documentType": prov.document_type,
                "effectiveDate": prov.effective_date,
                "size_bytes": p.stat().st_size,
                "sourceHash": prov.source_hash,
                **extra,
            })

        cross_warning = None
        if len(contracts_seen) > 1:
            cross_warning = (
                f"Phát hiện tài liệu thuộc {len(contracts_seen)} mã hợp đồng khác nhau ({', '.join(contracts_seen.keys())}) — "
                "cần kiểm chứng mối liên hệ (HĐ cũ / tái tục / phụ lục) trước khi sử dụng."
            )
        return {
            "root_dir": str(base),
            "count": len(items),
            "contracts_detected": contracts_seen,
            "cross_contract_warning": cross_warning,
            "documents": items,
        }

    @tool(
        name="search_contract_documents",
        description="Tìm kiếm từ khóa không phân biệt dấu xuyên mọi định dạng hồ sơ (.pdf, .docx, .xlsx, .xls, .md, .txt, .csv, .eml), trả về đúng hợp đồng, phiên bản, trang PDF hoặc sheet + dòng + ô Excel.",
        category="discovery",
        risk=RISK_READ,
        parallel=True,
    )
    def search_contract_documents(query: str, root_dir: str = ".", file_pattern: str = "", max_results: int = 25) -> Dict[str, Any]:
        """Tìm kiếm toàn văn trên mọi loại tài liệu trong thư mục hồ sơ.
        query: Từ khóa hoặc cụm từ cần tìm (hỗ trợ tiếng Việt không dấu)
        root_dir: Thư mục hoặc đường dẫn 1 tệp cụ thể
        file_pattern: Lọc tên tệp (vd '*.pdf', '*.xlsx', để trống = mọi tệp)
        max_results: Số chỗ khớp tối đa (mặc định 25, tối đa 60)
        """
        import fnmatch

        base = _guard_path(root_dir, allowed_roots)
        needle = fold_vi(query)
        if not needle:
            raise ValueError("query không được rỗng.")
        cap = max(1, min(int(max_results or 25), 60))

        hits: List[Dict[str, Any]] = []
        evidence_list: List[Dict[str, Any]] = []
        for p in _iter_docs(base):
            if file_pattern.strip() and not fnmatch.fnmatch(p.name.lower(), file_pattern.strip().lower()):
                continue
            prov = resolve_document_provenance(p)
            if p.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
                try:
                    with _WorkbookHandle(p) as wb:
                        for sh in wb.sheet_names:
                            if wb.is_hidden(sh):
                                continue
                            max_r, max_c = wb.dimensions(sh)
                            amap = wb.merge_anchor_map(sh)
                            for r in range(1, min(max_r, 2000) + 1):
                                for c in range(1, min(max_c, 60) + 1):
                                    info = wb.cell_info(sh, r, c, amap)
                                    if needle in fold_vi(f"{info['display']} {info['formula'] or ''}"):
                                        ev = _make_ev(prov, sheet=sh, cell_range=info["cell"], raw_value=info["display"])
                                        hits.append({
                                            "path": str(p),
                                            "fileName": prov.file_name,
                                            "contractId": prov.contract_id,
                                            "version": prov.contract_version,
                                            "sheet": sh,
                                            "excel_row": r,
                                            "cell": info["cell"],
                                            "snippet": info["display"][:220],
                                            "formula": info["formula"],
                                            "citation": ev["citation"],
                                        })
                                        if len(evidence_list) < 10:
                                            evidence_list.append(ev)
                                        if len(hits) >= cap:
                                            break
                                if len(hits) >= cap:
                                    break
                            if len(hits) >= cap:
                                break
                except Exception:
                    continue
            else:
                try:
                    text, method, _ = _read_text_with_pages(p)
                except Exception:
                    continue
                lines = text.splitlines()
                pmap = _page_map(lines)
                for idx, line in enumerate(lines, 1):
                    if needle in fold_vi(line):
                        pno = pmap[idx]
                        lo, hi = max(1, idx - 1), min(len(lines), idx + 1)
                        ctx_text = " // ".join(f"L{k}: {lines[k - 1].strip()[:180]}" for k in range(lo, hi + 1) if lines[k - 1].strip())
                        ev = _make_ev(prov, page=pno, section=f"dòng {idx}", raw_value=line.strip()[:200], extraction_method=method)
                        hits.append({
                            "path": str(p),
                            "fileName": prov.file_name,
                            "contractId": prov.contract_id,
                            "version": prov.contract_version,
                            "page": pno,
                            "line": idx,
                            "snippet": ctx_text[:400],
                            "citation": ev["citation"],
                        })
                        if len(evidence_list) < 10:
                            evidence_list.append(ev)
                        if len(hits) >= cap:
                            break
            if len(hits) >= cap:
                break

        return {
            "query": query,
            "found": len(hits),
            "hits": hits,
            "evidence": evidence_list,
        }

    @tool(
        name="find_document_versions",
        description="Gom nhóm và sắp xếp các phiên bản tài liệu (HĐ gốc, HĐ tái tục, SĐBS E1/E2…, bảng phí v1/v2) theo hợp đồng và thứ tự hiệu lực, cảnh báo khi phát hiện nhiều mã hợp đồng khác nhau.",
        category="discovery",
        risk=RISK_READ,
        parallel=True,
    )
    def find_document_versions(root_dir: str = ".", contract_id: str = "") -> Dict[str, Any]:
        """Xác định chuỗi phiên bản hợp đồng và văn bản sửa đổi theo thời gian.
        root_dir: Thư mục hồ sơ
        contract_id: Lọc theo mã hợp đồng cụ thể (bỏ trống = kiểm tra toàn bộ)
        """
        base = _guard_path(root_dir, allowed_roots)
        wanted = fold_vi(contract_id)
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for p in _iter_docs(base):
            prov = resolve_document_provenance(p)
            if wanted and wanted not in fold_vi(f"{prov.contract_id} {prov.file_name}"):
                continue
            key = prov.contract_id or "(chưa rõ mã HĐ)"
            priority = 0 if prov.document_type == "hop_dong_goc" else 1 if prov.document_type == "phu_luc_hop_dong" else 2 if prov.document_type == "chung_tu_sdbs" else 3
            grouped.setdefault(key, []).append({
                "path": str(p),
                "fileName": prov.file_name,
                "documentType": prov.document_type,
                "version": prov.contract_version,
                "effectiveDate": prov.effective_date,
                "sourceHash": prov.source_hash,
                "_order": (priority, prov.effective_date or "", prov.contract_version, prov.file_name),
            })

        result_groups = {}
        for cid, entries in grouped.items():
            entries.sort(key=lambda x: x["_order"])
            for e in entries:
                e.pop("_order", None)
            result_groups[cid] = entries

        return {
            "contracts_count": len(result_groups),
            "versions_by_contract": result_groups,
            "precedence_rule": "Thứ tự ưu tiên pháp lý: SĐBS mới nhất > Hợp đồng & Phụ lục > Quy tắc bảo hiểm; bản tiếng Việt thắng bản tiếng Anh.",
        }

    @tool(
        name="identify_document_type",
        description="Phân loại chi tiết 1 chứng từ cụ thể (HĐ gốc, tái tục, phụ lục, SĐBS, bảng phí, danh sách NĐBH, quy tắc, email) kèm mã hợp đồng, phiên bản, ngày hiệu lực và ngôn ngữ.",
        category="discovery",
        risk=RISK_READ,
        parallel=True,
    )
    def identify_document_type(file_path: str) -> Dict[str, Any]:
        """Nhận diện loại tài liệu, mã hợp đồng, phiên bản và ngày hiệu lực.
        file_path: Đường dẫn tới tệp cần kiểm tra
        """
        target = _guard_path(file_path, allowed_roots)
        head = ""
        if target.suffix.lower() not in (".xlsx", ".xlsm", ".xls"):
            try:
                head, _, _ = _read_text_with_pages(target)
                head = head[:4000]
            except Exception:
                head = ""
        prov = resolve_document_provenance(target, head)
        lang = "bilingual" if (re.search(r"\b(insured|premium|benefit|policy)\b", head, re.I) and re.search(r"[ăâđêôơư]", head, re.I)) else ("vi" if re.search(r"[ăâđêôơư]", head, re.I) else "en_or_numeric")
        return {
            "file": target.name,
            "contractId": prov.contract_id,
            "contractVersion": prov.contract_version,
            "documentType": prov.document_type,
            "effectiveDate": prov.effective_date,
            "language_mode": lang,
            "sourceHash": prov.source_hash,
            "evidence": _make_ev(prov, section="Phân loại chứng từ"),
        }

    @tool(
        name="find_contract_appendices",
        description="Tìm toàn bộ Phụ lục và Văn bản SĐBS (.E1, .E2…) của hợp đồng, trích các Điều khoản gốc bị sửa đổi/bổ sung kèm số trang để tránh trả lời nhầm theo bản gốc cũ.",
        category="discovery",
        risk=RISK_READ,
        parallel=True,
    )
    def find_contract_appendices(root_dir: str = ".", article: str = "") -> Dict[str, Any]:
        """Tìm phụ lục, văn bản SĐBS và các điều khoản được sửa đổi.
        root_dir: Thư mục hồ sơ
        article: Số điều cụ thể cần kiểm tra sửa đổi (vd '10' hoặc '10.2'; bỏ trống = mọi điều)
        """
        base = _guard_path(root_dir, allowed_roots)
        found = []
        evidence_list = []
        for p in _iter_docs(base):
            if p.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
                continue
            prov = resolve_document_provenance(p)
            if prov.document_type not in ("chung_tu_sdbs", "phu_luc_hop_dong"):
                continue
            try:
                text, method, _ = _read_text_with_pages(p)
            except Exception:
                continue
            lines = text.splitlines()
            pmap = _page_map(lines)
            articles_mentioned = sorted(set(_ARTICLE_REF_RE.findall(text)))
            excerpts = []
            if article.strip():
                pat = re.compile(rf"(?:Điều|ĐIỀU|Article)\s+{re.escape(article.strip())}\b", re.I)
                for idx, line in enumerate(lines, 1):
                    if pat.search(line):
                        lo, hi = max(1, idx - 1), min(len(lines), idx + 6)
                        excerpts.append({
                            "page": pmap[idx],
                            "line_from": lo,
                            "line_to": hi,
                            "text": "\n".join(lines[lo - 1 : hi]),
                        })
            ev = _make_ev(prov, page=pmap[1] if len(pmap) > 1 else None, section=f"Phụ lục / SĐBS ({prov.contract_version})", extraction_method=method)
            evidence_list.append(ev)
            found.append({
                "path": str(p),
                "fileName": prov.file_name,
                "contractId": prov.contract_id,
                "version": prov.contract_version,
                "documentType": prov.document_type,
                "effectiveDate": prov.effective_date,
                "articles_referenced": articles_mentioned,
                "matching_excerpts": excerpts,
                "citation": ev["citation"],
            })
        return {
            "count": len(found),
            "appendices_and_amendments": found,
            "evidence": evidence_list,
        }

    @tool(
        name="search_contract_emails",
        description="Tìm kiếm và đọc email (.eml) trong hồ sơ (email yêu cầu SĐBS, email chấp thuận, trao đổi điều chỉnh phí), trả về tiêu đề, ngày gửi, nội dung tóm tắt và danh sách tệp đính kèm.",
        category="email",
        risk=RISK_READ,
        parallel=True,
    )
    def search_contract_emails(root_dir: str = ".", query: str = "") -> Dict[str, Any]:
        """Tìm email .eml trong thư mục hồ sơ.
        root_dir: Thư mục hồ sơ
        query: Từ khóa lọc theo tiêu đề/nội dung email (bỏ trống = liệt kê mọi email)
        """
        base = _guard_path(root_dir, allowed_roots)
        needle = fold_vi(query)
        emails_out = []
        for p in _iter_docs(base):
            if p.suffix.lower() != ".eml":
                continue
            prov = resolve_document_provenance(p)
            msg = email.message_from_bytes(p.read_bytes(), policy=email.policy.default)
            subject = str(msg.get("Subject") or "")
            date_hdr = str(msg.get("Date") or "")
            text, _, _ = _read_text_with_pages(p)
            if needle and needle not in fold_vi(text):
                continue
            atts = [att.get_filename() or "attachment" for att in msg.iter_attachments()]
            emails_out.append({
                "path": str(p),
                "fileName": p.name,
                "subject": subject,
                "date": date_hdr,
                "attachments": atts,
                "preview": text[:1200],
                "evidence": _make_ev(prov, section=f"Email: {subject[:80]}"),
            })
        return {"count": len(emails_out), "emails": emails_out}

    @tool(
        name="list_email_attachments",
        description="Liệt kê toàn bộ tệp đính kèm bên trong một file email (.eml) kèm loại tệp và dung lượng.",
        category="email",
        risk=RISK_READ,
        parallel=True,
    )
    def list_email_attachments(file_path: str) -> Dict[str, Any]:
        """Liệt kê tệp đính kèm trong email .eml.
        file_path: Đường dẫn tới file .eml
        """
        target = _guard_path(file_path, allowed_roots)
        if target.suffix.lower() != ".eml":
            raise ValueError("list_email_attachments hỗ trợ tệp .eml.")
        msg = email.message_from_bytes(target.read_bytes(), policy=email.policy.default)
        atts = []
        for idx, att in enumerate(msg.iter_attachments(), 1):
            payload = att.get_payload(decode=True) or b""
            atts.append({
                "index": idx,
                "fileName": att.get_filename() or f"attachment_{idx}",
                "contentType": att.get_content_type(),
                "size_bytes": len(payload),
            })
        prov = resolve_document_provenance(target)
        return {
            "file": target.name,
            "subject": str(msg.get("Subject") or ""),
            "attachment_count": len(atts),
            "attachments": atts,
            "evidence": _make_ev(prov, section="Tệp đính kèm email"),
        }

    # ---------------- 5.2 Đọc và hiểu PDF, Word, bảng biểu & OCR ----------------
    @tool(
        name="get_document_structure",
        description="Đọc mục lục cấu trúc (Chương / Điều / Phụ lục / vị trí bảng / số trang PDF) và ước lượng token của tệp PDF, Word (.docx) hoặc Markdown/Text trước khi đọc chi tiết.",
        category="document",
        risk=RISK_READ,
        parallel=True,
    )
    def get_document_structure(file_path: str) -> Dict[str, Any]:
        """Xem mục lục phân cấp, số trang và vị trí bảng của tài liệu.
        file_path: Đường dẫn tệp (.pdf, .docx, .md, .txt)
        """
        target = _guard_path(file_path, allowed_roots)
        if target.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
            with _WorkbookHandle(target) as wb:
                return {
                    "file": target.name,
                    "kind": "excel",
                    "sheets": wb.sheet_names,
                    "note": "Đây là tệp Excel — hãy dùng list_workbook_sheets / describe_worksheet / detect_table_regions để đọc có cấu trúc.",
                }
        text, method, page_count = _read_text_with_pages(target)
        prov = resolve_document_provenance(target, text)
        lines = text.splitlines()
        pmap = _page_map(lines)
        headings = []
        table_blocks = []
        in_tbl = False
        for idx, raw in enumerate(lines, 1):
            s = raw.strip()
            if _HEADING_RE.match(s) and len(s) <= 180 and not _PAGE_MARKER_RE.match(s):
                headings.append({"line": idx, "page": pmap[idx], "title": s[:140]})
            is_tbl = s.startswith("|") and s.endswith("|")
            if is_tbl and not in_tbl:
                table_blocks.append({"start_line": idx, "page": pmap[idx]})
                in_tbl = True
            elif not is_tbl:
                in_tbl = False
        return {
            "file": prov.file_name,
            "contractId": prov.contract_id,
            "version": prov.contract_version,
            "documentType": prov.document_type,
            "total_lines": len(lines),
            "total_pages": page_count,
            "available_pages": _extract_page_numbers(lines),
            "estimated_tokens": max(1, len(text) // 3),
            "headings": headings[:100],
            "tables": table_blocks[:40],
            "evidence": _make_ev(prov, page=f"1–{page_count}" if page_count > 1 else 1, section="Mục lục tài liệu", extraction_method=method),
        }

    @tool(
        name="read_document_page",
        description="Nhảy thẳng và đọc đúng trang PDF/Markdown theo số trang (page đến page_to); hỗ trợ include_adjacent=true để đọc kèm trang liền trước/sau khi bảng hoặc điều khoản kéo dài qua nhiều trang.",
        category="document",
        risk=RISK_READ,
        parallel=True,
    )
    def read_document_page(file_path: str, page: int, page_to: int = 0, include_adjacent: bool = False) -> Dict[str, Any]:
        """Đọc chính xác theo số trang PDF (có thể mở rộng trang liền kề cho bảng nối trang).
        file_path: Đường dẫn tới tệp (.pdf, .md có mốc trang)
        page: Số trang bắt đầu (từ 1)
        page_to: Số trang kết thúc (bỏ trống hoặc 0 = chỉ đọc trang `page`)
        include_adjacent: True = tự động mở rộng thêm 1 trang trước và 1 trang sau
        """
        target = _guard_path(file_path, allowed_roots)
        text, method, total_pages = _read_text_with_pages(target)
        prov = resolve_document_provenance(target, text)
        lines = text.splitlines()
        avail = _extract_page_numbers(lines)
        if not avail:
            raise ValueError(f"Tệp '{target.name}' chưa tách số trang — hãy dùng read_document_range(file_path, start_line, end_line).")

        p1 = max(1, int(page))
        p2 = max(p1, int(page_to)) if page_to and int(page_to) > 0 else p1
        if include_adjacent:
            p1 = max(avail[0], p1 - 1)
            p2 = min(avail[-1], p2 + 1)
        if p2 - p1 > 8:
            p2 = p1 + 8

        pmap = _page_map(lines)
        selected_lines = [(idx, lines[idx - 1]) for idx in range(1, len(lines) + 1) if pmap[idx] is not None and p1 <= pmap[idx] <= p2]
        if not selected_lines:
            raise ValueError(f"Tệp '{target.name}' chỉ có các trang {avail[0]}–{avail[-1]} (không có trang {p1}–{p2}).")

        pages_read = sorted({pmap[idx] for idx, _ in selected_lines if pmap[idx] is not None})
        rendered = "\n".join(f"L{idx}: {ln}" for idx, ln in selected_lines)
        page_label = _format_page_range(pages_read)
        return {
            "file": prov.file_name,
            "contractId": prov.contract_id,
            "version": prov.contract_version,
            "pages": pages_read,
            "total_pages": total_pages,
            "line_from": selected_lines[0][0],
            "line_to": selected_lines[-1][0],
            "text": rendered,
            "next_hint": f"Đọc tiếp trang sau: page={pages_read[-1] + 1}" if pages_read[-1] < avail[-1] else "Đã tới trang cuối.",
            "evidence": _make_ev(prov, page=page_label, section=f"Trang {page_label}", extraction_method=method),
        }

    @tool(
        name="read_document_range",
        description="Đọc chính xác một khoảng dòng (start_line đến end_line) của tệp PDF, Word (.docx), Markdown hoặc Text kèm số dòng, số trang PDF và chứng từ kiểm chứng.",
        category="document",
        risk=RISK_READ,
        parallel=True,
    )
    def read_document_range(file_path: str, start_line: int = 1, end_line: int = 120) -> Dict[str, Any]:
        """Đọc khoảng dòng cụ thể của tài liệu.
        file_path: Đường dẫn tệp (.pdf, .docx, .md, .txt, .eml)
        start_line: Dòng bắt đầu (tính từ 1)
        end_line: Dòng kết thúc (tối đa 250 dòng mỗi lần)
        """
        target = _guard_path(file_path, allowed_roots)
        text, method, _ = _read_text_with_pages(target)
        prov = resolve_document_provenance(target, text)
        lines = text.splitlines()
        total = len(lines)
        s = max(1, int(start_line or 1))
        e = min(total, max(s, int(end_line or (s + 119))))
        if e - s + 1 > 250:
            e = s + 249
        if s > total:
            raise ValueError(f"Tệp '{target.name}' chỉ có {total} dòng (yêu cầu start_line={s}).")

        pmap = _page_map(lines)
        pages_in_win = sorted({pmap[i] for i in range(s, e + 1) if pmap[i] is not None})
        rendered = "\n".join(f"L{i}: {lines[i - 1]}" for i in range(s, e + 1))
        return {
            "file": prov.file_name,
            "contractId": prov.contract_id,
            "version": prov.contract_version,
            "line_from": s,
            "line_to": e,
            "total_lines": total,
            "pages": pages_in_win,
            "text": rendered,
            "next_hint": f"Đọc tiếp: start_line={e + 1}, end_line={min(total, e + 120)}" if e < total else "Đã tới cuối tệp.",
            "evidence": _make_ev(prov, page=_format_page_range(pages_in_win), section=f"dòng {s}–{e}", extraction_method=method),
        }

    @tool(
        name="extract_document_table",
        description="Trích xuất các bảng biểu (dạng có cấu trúc cột/dòng) từ tài liệu PDF/Word/Markdown theo số trang hoặc toàn văn, tự nhận diện bảng kéo dài qua nhiều trang.",
        category="document",
        risk=RISK_READ,
        parallel=True,
    )
    def extract_document_table(file_path: str, page: int = 0, table_index: int = 0) -> Dict[str, Any]:
        """Trích xuất bảng từ PDF/Word/Markdown thành cấu trúc hàng/cột kèm số trang.
        file_path: Đường dẫn tệp (.pdf, .docx, .md)
        page: Lọc bảng thuộc số trang cụ thể (0 = mọi trang)
        table_index: Chọn bảng thứ N (0 = trả tóm tắt tất cả bảng, >=1 = trả đủ hàng cột của bảng đó)
        """
        target = _guard_path(file_path, allowed_roots)
        text, method, _ = _read_text_with_pages(target)
        prov = resolve_document_provenance(target, text)
        lines = text.splitlines()
        pmap = _page_map(lines)

        tables: List[Dict[str, Any]] = []
        buf: List[Tuple[int, str]] = []

        def flush() -> None:
            if not buf:
                return
            rows_parsed = []
            for ln_no, raw in buf:
                cells = [c.strip() for c in raw.strip().strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c or "") for c in cells):
                    continue
                rows_parsed.append({"line": ln_no, "page": pmap[ln_no], "cells": cells})
            if rows_parsed:
                pages_set = sorted({r["page"] for r in rows_parsed if r["page"] is not None})
                tables.append({
                    "table_index": len(tables) + 1,
                    "pages": pages_set,
                    "line_from": buf[0][0],
                    "line_to": buf[-1][0],
                    "headers": rows_parsed[0]["cells"],
                    "row_count": max(0, len(rows_parsed) - 1),
                    "rows": rows_parsed[1:61],
                })
            buf.clear()

        for idx, raw in enumerate(lines, 1):
            s = raw.strip()
            if s.startswith("|") and s.endswith("|"):
                buf.append((idx, s))
            else:
                flush()
        flush()

        if page and int(page) > 0:
            tables = [t for t in tables if int(page) in t["pages"]]
        if table_index and int(table_index) > 0:
            chosen = [t for t in tables if t["table_index"] == int(table_index)]
            tables = chosen

        first_pages = _format_page_range(tables[0]["pages"]) if tables else None
        return {
            "file": prov.file_name,
            "table_count": len(tables),
            "tables": tables[:15],
            "evidence": _make_ev(prov, page=first_pages, section="Trích bảng tài liệu", extraction_method=method, verification_status="verified" if tables else "not_found"),
        }

    @tool(
        name="inspect_ocr_quality",
        description="Đánh giá chất lượng lớp chữ / OCR của tệp PDF hoặc Markdown OCR: phát hiện trang trống (bản scan), trang lỗi font tiếng Việt, bảng bị dàn phẳng và đề xuất đúng các trang cần OCR lại.",
        category="ocr",
        risk=RISK_READ,
        parallel=True,
    )
    def inspect_ocr_quality(file_path: str) -> Dict[str, Any]:
        """Kiểm tra chất lượng chữ/OCR từng trang và đề xuất trang cần OCR lại.
        file_path: Đường dẫn tới tệp PDF hoặc tệp OCR (.md/.txt)
        """
        target = _guard_path(file_path, allowed_roots)
        text, method, total_pages = _read_text_with_pages(target)
        prov = resolve_document_provenance(target, text)
        lines = text.splitlines()
        pmap = _page_map(lines)

        by_page: Dict[int, List[str]] = {}
        for idx, line in enumerate(lines, 1):
            if _PAGE_MARKER_RE.match(line.strip()):
                continue
            p = pmap[idx] or 1
            by_page.setdefault(p, []).append(line)

        empty_pages: List[int] = []
        broken_font_pages: List[int] = []
        suspect_ocr_pages: List[int] = []
        for pno, plines in sorted(by_page.items()):
            body = "\n".join(plines).strip()
            if len(body) < 40:
                empty_pages.append(pno)
                continue
            words = re.findall(r"[^\W_]+", body)
            if len(words) >= 40:
                broken_ratio = sum(1 for w in words if _MIXED_BROKEN_WORD.fullmatch(w)) / len(words)
                if broken_ratio > 0.02:
                    broken_font_pages.append(pno)
            if "(?)" in body or "OCR_NGHI_NGO" in body or "unverified" in body.lower():
                suspect_ocr_pages.append(pno)

        pages_needing_ocr = sorted(set(empty_pages + broken_font_pages + suspect_ocr_pages))
        quality_status = "good" if not pages_needing_ocr else "needs_targeted_ocr"
        return {
            "file": prov.file_name,
            "total_pages": total_pages,
            "quality_status": quality_status,
            "empty_or_scan_pages": empty_pages,
            "broken_vietnamese_font_pages": broken_font_pages,
            "suspect_ocr_pages": suspect_ocr_pages,
            "recommended_reocr_pages": pages_needing_ocr,
            "next_step": (
                f"Gọi request_targeted_ocr(file_path='{target}', pages='{','.join(str(p) for p in pages_needing_ocr[:10])}')"
                if pages_needing_ocr
                else "Chất lượng chữ đạt yêu cầu, có thể đọc trực tiếp."
            ),
            "evidence": _make_ev(
                prov,
                page=_format_page_range(pages_needing_ocr) if pages_needing_ocr else f"1–{total_pages}",
                section="Kiểm định chất lượng OCR",
                extraction_method=method,
                verification_status="needs_confirmation" if pages_needing_ocr else "verified",
            ),
        }

    @tool(
        name="request_targeted_ocr",
        description="Gọi dịch vụ ocr_pro nội bộ (:8005) để OCR lại CHỈ ĐÚNG các trang cần thiết (vd pages='12-14' hoặc '5,8'), tái sử dụng bộ nhớ đệm OCR nếu tệp không đổi và trả về chữ + bảng đã làm sạch.",
        category="ocr",
        risk=RISK_READ,
        parallel=False,
        timeout_s=300.0,
    )
    def request_targeted_ocr(file_path: str, pages: str, dpi: int = 200) -> Dict[str, Any]:
        """OCR mục tiêu đúng dải trang bằng dịch vụ ocr_pro hiện có (không OCR thừa toàn tệp).
        file_path: Đường dẫn tới tệp PDF hoặc ảnh cần OCR
        pages: Danh sách/dải trang cần OCR, vd '1-3' hoặc '5,12-14'
        dpi: Độ phân giải render PDF (mặc định 200)
        """
        from ..bhsk.ocr_client import BhskOcrClient
        from ..bhsk.postprocess import preprocess_ocr_result

        target = _guard_path(file_path, allowed_roots)
        if not (pages or "").strip():
            raise ValueError("Cần chỉ rõ tham số pages (vd '1-3' hoặc '12') để OCR mục tiêu.")
        prov = resolve_document_provenance(target)
        ocr_client = BhskOcrClient()
        raw_ocr, ingest_meta = ocr_client.load_or_ocr(target, pages=pages.strip(), dpi=int(dpi or 200))
        prep = preprocess_ocr_result(raw_ocr, target.name)
        cleaned_pages = []
        for pg in raw_ocr.get("pages") or []:
            cleaned_pages.append({
                "page": pg.get("page_number") or pg.get("page"),
                "text": (pg.get("markdown") or pg.get("text") or "")[:6000],
            })
        return {
            "file": prov.file_name,
            "requested_pages": pages.strip(),
            "ingest_meta": ingest_meta,
            "stats": prep.get("stats"),
            "warnings": (prep.get("warnings") or [])[:20],
            "pages": cleaned_pages,
            "evidence": _make_ev(
                prov,
                page=pages.strip(),
                section=f"OCR mục tiêu trang {pages.strip()}",
                extraction_method="ocr",
                verification_status="needs_confirmation" if prep.get("warnings") else "verified",
            ),
        }

    return [
        list_contract_documents,
        search_contract_documents,
        find_document_versions,
        identify_document_type,
        find_contract_appendices,
        search_contract_emails,
        list_email_attachments,
        get_document_structure,
        read_document_page,
        read_document_range,
        extract_document_table,
        inspect_ocr_quality,
        request_targeted_ocr,
    ]
