"""Bộ 12 công cụ đọc và phân tích Excel / Worksheet có cấu trúc cho Qwen3.8 offline (Mục 5.3).

Nguyên tắc bắt buộc:
- Chỉ đọc (read-only), KHÔNG thực thi macro VBA, KHÔNG mở liên kết tệp ngoài (external link), có kiểm tra zip-bomb & tệp mật khẩu.
- Không dàn phẳng toàn bộ Excel thành văn bản thô; luôn giữ nguyên cấu trúc sheet, vùng bảng, tiêu đề nhiều tầng, ô gộp (merged_from),
  giá trị đã lưu (cached value), công thức gốc, định dạng số/%, đơn vị tính và tọa độ ô chính xác (Sheet!ColRow).
- Mọi kết quả đều gắn chuẩn bằng chứng Evidence (contractId, contractVersion, fileName, sheet, cellRange, sourceHash).
"""

from __future__ import annotations

import csv
import datetime as dt
import re
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string, get_column_letter

from ..evidence import DocumentProvenance, fold_vi, resolve_document_provenance
from ..tools import RISK_READ, Tool, tool

EXCEL_WORKBOOK_SUFFIXES = (".xlsx", ".xlsm")
VALUE_ONLY_SUFFIXES = (".xls", ".csv", ".tsv")
ZIP_MAX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
MAX_RANGE_CELLS = 500
MAX_TRACE_DEPTH = 8
MAX_TRACE_NODES = 120
TOTAL_PREFIXES = ("tong cong", "cong", "total", "grand total", "subtotal", "sub-total")

_CELL_REF_RE = re.compile(
    r"(?:'(?P<qsheet>(?:[^']|'')+)'|(?P<sheet>[A-Za-z0-9_.\-\u00C0-\u024F\u1E00-\u1EFF]+))!"
    r"\$?(?P<c1>[A-Za-z]{1,3})\$?(?P<r1>\d+)(?::\$?(?P<c2>[A-Za-z]{1,3})\$?(?P<r2>\d+))?"
    r"|(?<![A-Za-z0-9_!])\$?(?P<lc1>[A-Za-z]{1,3})\$?(?P<lr1>\d+)(?::\$?(?P<lc2>[A-Za-z]{1,3})\$?(?P<lr2>\d+))?(?![A-Za-z0-9_(])"
)
_SINGLE_CELL_RE = re.compile(r"^(?:(?:'([^']+)'|([^'!]+))!)?\$?([A-Za-z]{1,3})\$?(\d+)$")
_RANGE_STR_RE = re.compile(
    r"^(?:(?:'([^']+)'|([^'!]+))!)?\$?([A-Za-z]{1,3})\$?(\d+):\$?([A-Za-z]{1,3})\$?(\d+)$"
)
_EXTERNAL_REF_RE = re.compile(r"\[[^\]]+\]")
_UNIT_RE = re.compile(r"\b(vnđ|vnd|usd|eur|đồng|triệu|nghìn|ngàn|%|/người|/năm|/tháng)\b", re.IGNORECASE)


def _guard_path(file_path: str, allowed_roots: Optional[Sequence[Path]] = None) -> Path:
    raw = str(file_path or "").strip()
    if not raw:
        raise ValueError("Cần truyền file_path.")
    if raw.startswith(("\\\\", "//")) or "\\\\?\\" in raw:
        raise PermissionError("Không cho phép truy cập đường dẫn mạng.")
    candidate = Path(raw).expanduser()
    if allowed_roots:
        roots = [Path(r).expanduser().resolve() for r in allowed_roots]
        target = (roots[0] / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        if not any(target.is_relative_to(r) for r in roots):
            raise PermissionError(f"Tệp '{target.name}' nằm ngoài phạm vi thư mục được phép.")
    else:
        target = candidate.resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp Excel: {file_path}")
    return target


def _guard_zip_safety(path: Path) -> None:
    raw_head = path.read_bytes()[:8]
    if raw_head.startswith(b"\xd0\xcf\x11\xe0") and path.suffix.lower() in EXCEL_WORKBOOK_SUFFIXES:
        raise ValueError(f"Tệp '{path.name}' có mật khẩu hoặc định dạng OLE không giải mã được — cần bỏ mật khẩu trước khi đọc.")
    try:
        with zipfile.ZipFile(path, "r") as zf:
            total = sum(info.file_size for info in zf.infolist())
            if total > ZIP_MAX_UNCOMPRESSED_BYTES:
                raise ValueError(f"Tệp '{path.name}' giải nén vượt quá {ZIP_MAX_UNCOMPRESSED_BYTES // (1024 * 1024)} MB — từ chối để đảm bảo an toàn.")
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Tệp '{path.name}' không phải tệp .xlsx hợp lệ hoặc bị hỏng.") from exc


def _format_cell_value(val: Any, number_format: str = "") -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, dt.datetime):
        return val.strftime("%d/%m/%Y") if val.hour == 0 and val.minute == 0 and val.second == 0 else val.strftime("%d/%m/%Y %H:%M")
    if isinstance(val, dt.date):
        return val.strftime("%d/%m/%Y")
    if isinstance(val, (int, float)):
        fmt_clean = re.sub(r'"[^"]*"|\\.|\[[^\]]*\]', "", number_format or "")
        if "%" in fmt_clean:
            pct = float(val) * 100.0
            s = f"{pct:.4f}".rstrip("0").rstrip(".")
            return f"{s}%"
        fval = float(val)
        if fval.is_integer():
            return f"{int(fval):,}".replace(",", ".")
        return f"{fval:,.4f}".rstrip("0").rstrip(".").replace(",", "§").replace(".", ",").replace("§", ".")
    return " ".join(str(val).split())


def _parse_num(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip().replace(" ", "").replace("VNĐ", "").replace("VND", "").replace("đ", "")
    is_pct = text.endswith("%")
    if is_pct:
        text = text[:-1]
    if not text:
        return None
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", text):
        num = float(text.replace(".", ""))
    elif re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", text):
        num = float(text.replace(",", ""))
    elif re.fullmatch(r"-?\d+(,\d+)?", text):
        num = float(text.replace(",", "."))
    elif re.fullmatch(r"-?\d+\.\d+", text):
        num = float(text)
    else:
        return None
    return num / 100.0 if is_pct else num


class _WorkbookHandle:
    """Nạp đồng thời giá trị đã lưu (data_only=True) và công thức gốc (data_only=False) an toàn chỉ-đọc."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.suffix = path.suffix.lower()
        self.prov: DocumentProvenance = resolve_document_provenance(path)
        self.wb_formula = None
        self.wb_values = None
        self._xls_sheets: Dict[str, List[List[Any]]] = {}
        self._xls_hidden: Set[str] = set()
        self._sheet_order: List[str] = []

        if self.suffix in EXCEL_WORKBOOK_SUFFIXES:
            _guard_zip_safety(path)
            self.wb_formula = load_workbook(str(path), data_only=False, keep_links=False)
            self.wb_values = load_workbook(str(path), data_only=True, keep_links=False)
            self._sheet_order = [ws.title for ws in self.wb_formula.worksheets]
        elif self.suffix == ".xls":
            import xlrd

            book = xlrd.open_workbook(str(path))
            for sh in book.sheets():
                self._sheet_order.append(sh.name)
                if getattr(sh, "visibility", 0) != 0:
                    self._xls_hidden.add(sh.name)
                rows: List[List[Any]] = []
                for r in range(sh.nrows):
                    row_vals: List[Any] = []
                    for cell in sh.row(r):
                        if cell.ctype == xlrd.XL_CELL_EMPTY:
                            row_vals.append(None)
                        elif cell.ctype == xlrd.XL_CELL_DATE:
                            try:
                                row_vals.append(xlrd.xldate_as_datetime(cell.value, book.datemode))
                            except Exception:
                                row_vals.append(cell.value)
                        else:
                            row_vals.append(cell.value)
                    rows.append(row_vals)
                self._xls_sheets[sh.name] = rows
        elif self.suffix in (".csv", ".tsv"):
            raw = path.read_bytes().decode("utf-8-sig", errors="replace")
            delim = "\t" if self.suffix == ".tsv" else max((",", ";", "\t"), key=raw[:2000].count)
            self._sheet_order = [path.stem]
            self._xls_sheets[path.stem] = [list(r) for r in csv.reader(raw.splitlines(), delimiter=delim)]
        else:
            raise ValueError(f"Định dạng '{self.suffix}' không phải bảng tính Excel/CSV.")

    def close(self) -> None:
        if self.wb_formula is not None:
            self.wb_formula.close()
        if self.wb_values is not None:
            self.wb_values.close()

    def __enter__(self) -> "_WorkbookHandle":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    def sheet_names(self) -> List[str]:
        return list(self._sheet_order)

    def pick_sheet(self, wanted: str = "") -> str:
        if not wanted or not wanted.strip():
            for name in self._sheet_order:
                if not self.is_hidden(name):
                    return name
            return self._sheet_order[0]
        w = wanted.strip().strip("'")
        for name in self._sheet_order:
            if name == w or name.lower() == w.lower():
                return name
        fw = fold_vi(w)
        for name in self._sheet_order:
            if fold_vi(name) == fw:
                return name
        if w.isdigit() and 1 <= int(w) <= len(self._sheet_order):
            return self._sheet_order[int(w) - 1]
        partial = [n for n in self._sheet_order if fw in fold_vi(n)]
        if len(partial) == 1:
            return partial[0]
        raise ValueError(f"Không tìm thấy sheet '{wanted}'. Các sheet hiện có: {self._sheet_order}")

    def is_hidden(self, sheet: str) -> bool:
        if self.wb_formula is not None:
            return self.wb_formula[sheet].sheet_state != "visible"
        return sheet in self._xls_hidden

    def dimensions(self, sheet: str) -> Tuple[int, int]:
        if self.wb_formula is not None:
            ws = self.wb_formula[sheet]
            return int(ws.max_row or 0), int(ws.max_column or 0)
        rows = self._xls_sheets.get(sheet) or []
        return len(rows), max((len(r) for r in rows), default=0)

    def merged_ranges(self, sheet: str) -> List[Tuple[int, int, int, int, str]]:
        """Trả danh sách (r1, c1, r2, c2, range_str) các vùng ô gộp."""
        if self.wb_formula is None:
            return []
        ws = self.wb_formula[sheet]
        out = []
        for rng in ws.merged_cells.ranges:
            out.append((rng.min_row, rng.min_col, rng.max_row, rng.max_col, str(rng)))
        return sorted(out)

    def merge_anchor_map(self, sheet: str) -> Dict[Tuple[int, int], Tuple[int, int, str]]:
        """Ánh xạ (row, col) -> (anchor_row, anchor_col, range_str) cho mọi ô trong vùng gộp."""
        amap: Dict[Tuple[int, int], Tuple[int, int, str]] = {}
        for r1, c1, r2, c2, rng_str in self.merged_ranges(sheet):
            if (r2 - r1 + 1) * (c2 - c1 + 1) > 10_000:
                continue
            for r in range(r1, r2 + 1):
                for c in range(c1, c2 + 1):
                    amap[(r, c)] = (r1, c1, rng_str)
        return amap

    def cell_info(self, sheet: str, row: int, col: int, anchor_map: Optional[Dict[Tuple[int, int], Tuple[int, int, str]]] = None) -> Dict[str, Any]:
        """Đọc chi tiết 1 ô: giá trị đã lưu, công thức gốc, định dạng, vùng gộp, có phải ô kế thừa gộp hay không."""
        coord = f"{get_column_letter(col)}{row}"
        if self.wb_formula is None:
            rows = self._xls_sheets.get(sheet) or []
            raw_v = rows[row - 1][col - 1] if 1 <= row <= len(rows) and 1 <= col <= len(rows[row - 1]) else None
            return {
                "cell": coord,
                "row": row,
                "col": get_column_letter(col),
                "value": raw_v,
                "display": _format_cell_value(raw_v),
                "formula": None,
                "number_format": "",
                "merged_range": None,
                "merged_from": None,
                "cached_missing": False,
            }

        ws_f = self.wb_formula[sheet]
        ws_v = self.wb_values[sheet]
        cf = ws_f.cell(row, col)
        cv = ws_v.cell(row, col)
        fval = cf.value
        vval = cv.value
        formula = fval if isinstance(fval, str) and fval.startswith("=") else None
        raw_val = vval if formula else fval
        num_fmt = str(cf.number_format or "")
        cached_missing = bool(formula and vval is None)

        merged_range = None
        merged_from = None
        amap = anchor_map if anchor_map is not None else self.merge_anchor_map(sheet)
        if (row, col) in amap:
            ar, ac, rng_str = amap[(row, col)]
            merged_range = rng_str
            if (ar, ac) != (row, col):
                merged_from = f"{get_column_letter(ac)}{ar}"
                if raw_val is None and formula is None:
                    anc_f = ws_f.cell(ar, ac).value
                    anc_v = ws_v.cell(ar, ac).value
                    raw_val = anc_v if isinstance(anc_f, str) and anc_f.startswith("=") else anc_f

        display = _format_cell_value(raw_val, num_fmt)
        if cached_missing and not display:
            display = f"[chưa tính cached: {formula}]"

        return {
            "cell": coord,
            "row": row,
            "col": get_column_letter(col),
            "value": raw_val,
            "display": display,
            "formula": formula,
            "number_format": num_fmt,
            "merged_range": merged_range,
            "merged_from": merged_from,
            "cached_missing": cached_missing,
        }

    def defined_names(self) -> Dict[str, str]:
        if self.wb_formula is None:
            return {}
        out: Dict[str, str] = {}
        for name, defn in list(self.wb_formula.defined_names.items())[:40]:
            out[str(name)] = str(getattr(defn, "attr_text", "") or "")
        return out

    def detect_regions(self, sheet: str) -> List[Dict[str, Any]]:
        """Phát hiện các vùng bảng tách biệt trong một sheet (kể cả sheet có nhiều bảng, tiêu đề nhiều tầng, dòng tổng cộng)."""
        max_r, max_c = self.dimensions(sheet)
        if max_r == 0 or max_c == 0:
            return []
        scan_r = min(max_r, 2000)
        scan_c = min(max_c, 60)
        amap = self.merge_anchor_map(sheet)

        row_spans: List[Tuple[int, int, int, int, List[str]]] = []
        for r in range(1, scan_r + 1):
            non_empty_cols = []
            texts = []
            for c in range(1, scan_c + 1):
                info = self.cell_info(sheet, r, c, amap)
                if info["display"]:
                    non_empty_cols.append(c)
                    texts.append(info["display"])
            if non_empty_cols:
                row_spans.append((r, min(non_empty_cols), max(non_empty_cols), len(non_empty_cols), texts))

        if not row_spans:
            return []

        # Gom các hàng liền kề (ngắt khi có >= 1 hàng trống hoặc đổi hẳn hình học bảng)
        groups: List[List[Tuple[int, int, int, int, List[str]]]] = [[row_spans[0]]]
        for item in row_spans[1:]:
            prev = groups[-1][-1]
            if item[0] - prev[0] <= 1:
                groups[-1].append(item)
            else:
                groups.append([item])

        regions: List[Dict[str, Any]] = []
        for idx, grp in enumerate(groups, 1):
            r1 = grp[0][0]
            r2 = grp[-1][0]
            c1 = min(x[1] for x in grp)
            c2 = max(x[2] for x in grp)
            # Xác định hàng tiêu đề (có thể 1 hoặc 2 tầng khi có ô gộp ngang phía trên)
            title_rows: List[int] = []
            header_rows: List[int] = []
            for row_item in grp[:5]:
                r_num, _, _, count_filled, texts = row_item
                is_single_banner = count_filled == 1 and (c2 - c1 + 1) >= 2
                # Nếu tất cả ô đều thuộc cùng 1 vùng gộp ngang toàn bảng -> dòng tiêu đề bảng
                full_merged = (r_num, c1) in amap and amap[(r_num, c1)][2].startswith(f"{get_column_letter(c1)}{r_num}:") and amap[(r_num, c1)][2].endswith(f"{get_column_letter(c2)}{r_num}")
                if (is_single_banner or full_merged) and not header_rows:
                    title_rows.append(r_num)
                    continue
                text_cells = sum(1 for t in texts if _parse_num(t) is None and not t.startswith("="))
                if not header_rows:
                    header_rows.append(r_num)
                elif len(header_rows) == 1 and text_cells >= max(2, count_filled - 1):
                    # Kiểm tra có ô gộp ngang ở hàng header_rows[0] -> tiêu đề 2 tầng
                    has_horiz_merge = any(
                        mr1 == header_rows[0] and mc2 > mc1 for mr1, mc1, mr2, mc2, _ in self.merged_ranges(sheet)
                    )
                    if has_horiz_merge:
                        header_rows.append(r_num)
                    else:
                        break
                else:
                    break

            data_start = (header_rows[-1] + 1) if header_rows else r1
            headers: List[Dict[str, Any]] = []
            for c in range(c1, c2 + 1):
                parts: List[str] = []
                for hr in header_rows:
                    t = self.cell_info(sheet, hr, c, amap)["display"]
                    if t and (not parts or parts[-1] != t):
                        parts.append(t)
                headers.append({"col": get_column_letter(c), "name": " / ".join(parts) if parts else f"Cột {get_column_letter(c)}"})

            # Tìm dòng tổng cộng & đơn vị
            total_rows = []
            units_found: List[str] = []
            for row_item in grp:
                r_num, _, _, _, texts = row_item
                joined = " ".join(texts)
                for um in _UNIT_RE.findall(joined):
                    if um not in units_found:
                        units_found.append(um)
                if texts and any(fold_vi(texts[0]).startswith(p) for p in TOTAL_PREFIXES):
                    total_rows.append(r_num)

            title_text = " | ".join(
                self.cell_info(sheet, tr, c1, amap)["display"] for tr in title_rows
            ).strip()
            rng_str = f"{get_column_letter(c1)}{r1}:{get_column_letter(c2)}{r2}"
            regions.append({
                "table_index": idx,
                "range": rng_str,
                "row_from": r1,
                "row_to": r2,
                "col_from": get_column_letter(c1),
                "col_to": get_column_letter(c2),
                "title": title_text,
                "title_rows": title_rows,
                "header_rows": header_rows,
                "data_row_from": data_start if data_start <= r2 else None,
                "total_rows": total_rows,
                "row_count": r2 - r1 + 1,
                "col_count": c2 - c1 + 1,
                "columns": headers,
                "units_detected": units_found[:6],
            })
        return regions


def _build_excel_evidence(
    wb: _WorkbookHandle,
    *,
    sheet: Optional[str],
    cell_range: Optional[str],
    section: Optional[str] = None,
    raw_value: Any = None,
    normalized_value: Any = None,
    unit: Optional[str] = None,
    verification_status: str = "verified",
) -> Dict[str, Any]:
    ev = wb.prov.make_evidence(
        sheet=sheet,
        cell_range=cell_range,
        section=section,
        raw_value=raw_value,
        normalized_value=normalized_value,
        unit=unit,
        extraction_method="original",
        verification_status=verification_status,
    )
    return {**ev.to_dict(), "citation": ev.citation()}


def _parse_single_cell_arg(cell: str, wb: _WorkbookHandle, sheet: str = "") -> Tuple[str, int, int]:
    m = _SINGLE_CELL_RE.match((cell or "").strip())
    if not m:
        raise ValueError("Tham số cell phải có dạng 'Sheet!C4' hoặc 'C4' kèm tham số sheet.")
    sh_raw = m.group(1) or m.group(2) or sheet
    target_sheet = wb.pick_sheet(sh_raw)
    return target_sheet, int(m.group(4)), column_index_from_string(m.group(3).upper())


def _build_header_for_cell(wb: _WorkbookHandle, sheet: str, row: int, col: int, regions: List[Dict[str, Any]]) -> Tuple[str, str]:
    col_letter = get_column_letter(col)
    col_name = f"Cột {col_letter}"
    row_label = ""
    amap = wb.merge_anchor_map(sheet)
    for reg in regions:
        if reg["row_from"] <= row <= reg["row_to"]:
            for h in reg["columns"]:
                if h["col"] == col_letter:
                    col_name = h["name"]
                    break
            c1 = column_index_from_string(reg["col_from"])
            row_label = wb.cell_info(sheet, row, c1, amap)["display"]
            break
    return col_name, row_label


def build_excel_tools(allowed_roots: Optional[Sequence[Path]] = None) -> List[Tool]:
    """Khởi tạo trọn bộ 12 công cụ Excel/Worksheet gắn phạm vi thư mục an toàn."""

    @tool(
        name="list_workbook_sheets",
        description="Liệt kê toàn bộ sheet trong tệp Excel (.xlsx/.xlsm/.xls/.csv): tên sheet, ẩn/hiện, kích thước vùng dữ liệu, số ô gộp, số công thức và tên định nghĩa.",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def list_workbook_sheets(file_path: str) -> Dict[str, Any]:
        """Liệt kê tất cả sheet của tệp Excel kèm tóm tắt cấu trúc.
        file_path: Đường dẫn tới tệp Excel (.xlsx, .xlsm, .xls, .csv)
        """
        target = _guard_path(file_path, allowed_roots)
        with _WorkbookHandle(target) as wb:
            sheets_info = []
            for name in wb.sheet_names:
                max_r, max_c = wb.dimensions(name)
                merges = wb.merged_ranges(name)
                formula_count = 0
                if wb.wb_formula is not None:
                    ws = wb.wb_formula[name]
                    for r in range(1, min(max_r, 2000) + 1):
                        for c in range(1, min(max_c, 60) + 1):
                            v = ws.cell(r, c).value
                            if isinstance(v, str) and v.startswith("="):
                                formula_count += 1
                dim = f"A1:{get_column_letter(max(1, max_c))}{max(1, max_r)}" if max_r and max_c else "(trống)"
                sheets_info.append({
                    "sheet": name,
                    "visible": not wb.is_hidden(name),
                    "dimensions": dim,
                    "rows": max_r,
                    "cols": max_c,
                    "merged_ranges_count": len(merges),
                    "formula_cells_count": formula_count,
                })
            return {
                "file": target.name,
                "sheet_count": len(sheets_info),
                "sheets": sheets_info,
                "defined_names": wb.defined_names(),
                "evidence": _build_excel_evidence(wb, sheet=wb.sheet_names[0] if wb.sheet_names else None, cell_range=None, section="Danh sách sheet"),
            }

    @tool(
        name="describe_worksheet",
        description="Mô tả cấu trúc một worksheet Excel: kích thước, các vùng bảng phát hiện được, tiêu đề nhiều tầng, ô gộp, dòng tổng cộng, đơn vị tính và các dòng mẫu đầu tiên.",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def describe_worksheet(file_path: str, sheet: str = "", sample_rows: int = 8) -> Dict[str, Any]:
        """Phân tích cấu trúc tổng quan một worksheet trước khi đọc chi tiết.
        file_path: Đường dẫn tới tệp Excel
        sheet: Tên hoặc số thứ tự sheet (bỏ trống = sheet hiện đầu tiên)
        sample_rows: Số dòng mẫu hiển thị mỗi bảng (mặc định 8, tối đa 25)
        """
        target = _guard_path(file_path, allowed_roots)
        cap_sample = max(1, min(int(sample_rows or 8), 25))
        with _WorkbookHandle(target) as wb:
            sh = wb.pick_sheet(sheet)
            max_r, max_c = wb.dimensions(sh)
            regions = wb.detect_regions(sh)
            merges = wb.merged_ranges(sh)
            amap = wb.merge_anchor_map(sh)
            samples = []
            for reg in regions[:6]:
                c1 = column_index_from_string(reg["col_from"])
                c2 = column_index_from_string(reg["col_to"])
                start_r = reg["data_row_from"] or reg["row_from"]
                end_r = min(reg["row_to"], start_r + cap_sample - 1)
                preview_rows = []
                for r in range(start_r, end_r + 1):
                    row_obj = {"excel_row": r, "cells": {}}
                    for c in range(c1, min(c2, c1 + 20) + 1):
                        info = wb.cell_info(sh, r, c, amap)
                        if info["display"] or info["formula"]:
                            entry: Dict[str, Any] = {"value": info["display"]}
                            if info["formula"]:
                                entry["formula"] = info["formula"]
                            if info["merged_from"]:
                                entry["merged_from"] = info["merged_from"]
                            row_obj["cells"][info["cell"]] = entry
                    preview_rows.append(row_obj)
                samples.append({"table_index": reg["table_index"], "range": reg["range"], "preview_rows": preview_rows})
            dim = f"A1:{get_column_letter(max(1, max_c))}{max(1, max_r)}" if max_r and max_c else "(trống)"
            return {
                "file": target.name,
                "sheet": sh,
                "visible": not wb.is_hidden(sh),
                "dimensions": dim,
                "table_regions": regions,
                "merged_cells_sample": [{"range": rng, "anchor_value": wb.cell_info(sh, r1, c1, amap)["display"]} for r1, c1, _, _, rng in merges[:30]],
                "samples": samples,
                "evidence": _build_excel_evidence(wb, sheet=sh, cell_range=dim, section=f"Cấu trúc sheet {sh}"),
            }

    @tool(
        name="detect_table_regions",
        description="Phát hiện toàn bộ các vùng bảng tách biệt trong một worksheet (tọa độ A1:F20, tiêu đề nhiều tầng, dòng bắt đầu dữ liệu, dòng tổng cộng, đơn vị tính).",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def detect_table_regions(file_path: str, sheet: str = "") -> Dict[str, Any]:
        """Xác định ranh giới từng bảng trong sheet Excel.
        file_path: Đường dẫn tệp Excel
        sheet: Tên hoặc số thứ tự sheet (bỏ trống = sheet đầu tiên)
        """
        target = _guard_path(file_path, allowed_roots)
        with _WorkbookHandle(target) as wb:
            sh = wb.pick_sheet(sheet)
            regions = wb.detect_regions(sh)
            overall = f"{regions[0]['range']}..{regions[-1]['range']}" if len(regions) > 1 else (regions[0]["range"] if regions else None)
            return {
                "file": target.name,
                "sheet": sh,
                "table_count": len(regions),
                "tables": regions,
                "evidence": _build_excel_evidence(wb, sheet=sh, cell_range=overall, section=f"Vùng bảng sheet {sh}"),
            }

    @tool(
        name="read_sheet_range",
        description="Đọc chính xác một vùng ô Excel (vd 'BangPhi!A1:F10' hoặc truyền sheet + row_from/row_to/col_from/col_to), giữ nguyên tọa độ ô, giá trị đã lưu, công thức và thông tin ô gộp.",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def read_sheet_range(
        file_path: str,
        sheet: str = "",
        cell_range: str = "",
        row_from: int = 1,
        row_to: int = 30,
        col_from: str = "A",
        col_to: str = "Z",
    ) -> Dict[str, Any]:
        """Đọc vùng ô Excel có cấu trúc theo tọa độ.
        file_path: Đường dẫn tệp Excel
        sheet: Tên sheet (bỏ trống nếu đã ghi trong cell_range dạng 'Sheet!A1:F10')
        cell_range: Tọa độ vùng dạng 'A1:F10' hoặc 'BangPhi!A1:F10' (ưu tiên nếu truyền)
        row_from: Hàng bắt đầu (từ 1, dùng khi không truyền cell_range)
        row_to: Hàng kết thúc (dùng khi không truyền cell_range)
        col_from: Cột bắt đầu (vd 'A')
        col_to: Cột kết thúc (vd 'H')
        """
        target = _guard_path(file_path, allowed_roots)
        with _WorkbookHandle(target) as wb:
            if cell_range and cell_range.strip():
                m = _RANGE_STR_RE.match(cell_range.strip())
                if not m:
                    raise ValueError("cell_range phải có dạng 'A1:F10' hoặc 'Sheet!A1:F10'.")
                sh = wb.pick_sheet(m.group(1) or m.group(2) or sheet)
                c1, c2 = sorted((column_index_from_string(m.group(3).upper()), column_index_from_string(m.group(5).upper())))
                r1, r2 = sorted((int(m.group(4)), int(m.group(6))))
            else:
                sh = wb.pick_sheet(sheet)
                max_r, max_c = wb.dimensions(sh)
                r1 = max(1, int(row_from or 1))
                r2 = min(max(1, max_r), max(r1, int(row_to or (r1 + 29))))
                c1 = column_index_from_string((col_from or "A").strip().upper())
                c2 = min(max(1, max_c), column_index_from_string((col_to or "Z").strip().upper()))
                if c1 > c2:
                    c1, c2 = c2, c1

            if (r2 - r1 + 1) * (c2 - c1 + 1) > MAX_RANGE_CELLS:
                raise ValueError(f"Vùng đọc quá lớn (> {MAX_RANGE_CELLS} ô) — hãy chia nhỏ số hàng hoặc chọn đúng cột.")

            amap = wb.merge_anchor_map(sh)
            rows_out = []
            cached_missing_cells = []
            for r in range(r1, r2 + 1):
                cells_out = {}
                for c in range(c1, c2 + 1):
                    info = wb.cell_info(sh, r, c, amap)
                    if info["display"] or info["formula"] or info["merged_range"]:
                        item: Dict[str, Any] = {"value": info["display"]}
                        if info["formula"]:
                            item["formula"] = info["formula"]
                        if info["merged_from"]:
                            item["merged_from"] = info["merged_from"]
                        elif info["merged_range"]:
                            item["merged_range"] = info["merged_range"]
                        if info["cached_missing"]:
                            item["cached_missing"] = True
                            cached_missing_cells.append(info["cell"])
                        cells_out[info["cell"]] = item
                rows_out.append({"excel_row": r, "cells": cells_out})

            rng_label = f"{get_column_letter(c1)}{r1}:{get_column_letter(c2)}{r2}"
            max_r, _ = wb.dimensions(sh)
            return {
                "file": target.name,
                "sheet": sh,
                "range": rng_label,
                "row_from": r1,
                "row_to": r2,
                "total_sheet_rows": max_r,
                "rows": rows_out,
                "cached_missing_warning": f"Có {len(cached_missing_cells)} ô công thức chưa có giá trị lưu (vd {cached_missing_cells[:5]}) — cần Excel tính lại hoặc đọc công thức gốc." if cached_missing_cells else None,
                "next_hint": f"Đọc tiếp: row_from={r2 + 1}, row_to={min(max_r, r2 + 30)}" if r2 < max_r else "Đã tới hàng cuối sheet.",
                "evidence": _build_excel_evidence(
                    wb,
                    sheet=sh,
                    cell_range=rng_label,
                    section=f"Dòng {r1}–{r2}",
                    verification_status="needs_confirmation" if cached_missing_cells else "verified",
                ),
            }

    @tool(
        name="read_table_rows",
        description="Đọc các dòng có cấu trúc của một bảng trong worksheet, gắn đúng tên cột (gồm cả tiêu đề gộp nhiều tầng) cùng tọa độ ô (vd C4), phân trang bằng offset/limit và đánh dấu dòng tổng cộng.",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def read_table_rows(
        file_path: str,
        sheet: str = "",
        table_index: int = 1,
        offset: int = 0,
        limit: int = 40,
        include_totals: bool = True,
    ) -> Dict[str, Any]:
        """Đọc từng dòng bảng Excel đã ánh xạ tên cột + tọa độ ô.
        file_path: Đường dẫn tệp Excel
        sheet: Tên sheet (bỏ trống = sheet đầu tiên)
        table_index: Số thứ tự bảng trong sheet (mặc định 1, xem bằng detect_table_regions)
        offset: Bỏ qua bao nhiêu dòng dữ liệu đầu (mặc định 0)
        limit: Số dòng trả về (mặc định 40, tối đa 100)
        include_totals: Có kèm dòng tổng cộng (đánh dấu is_total=true) hay không
        """
        target = _guard_path(file_path, allowed_roots)
        cap = max(1, min(int(limit or 40), 100))
        skip = max(0, int(offset or 0))
        with _WorkbookHandle(target) as wb:
            sh = wb.pick_sheet(sheet)
            regions = wb.detect_regions(sh)
            if not regions:
                raise ValueError(f"Sheet '{sh}' không có dữ liệu bảng.")
            idx = max(1, int(table_index or 1))
            if idx > len(regions):
                raise ValueError(f"Sheet '{sh}' chỉ có {len(regions)} bảng (yêu cầu table_index={idx}).")
            reg = regions[idx - 1]
            c1 = column_index_from_string(reg["col_from"])
            c2 = column_index_from_string(reg["col_to"])
            start_r = reg["data_row_from"] or reg["row_from"]
            total_set = set(reg["total_rows"])
            amap = wb.merge_anchor_map(sh)

            all_data_rows = [r for r in range(start_r, reg["row_to"] + 1) if include_totals or r not in total_set]
            sliced = all_data_rows[skip : skip + cap]
            records = []
            for r in sliced:
                row_data: Dict[str, Any] = {}
                for col_idx, col_meta in enumerate(reg["columns"], start=c1):
                    info = wb.cell_info(sh, r, col_idx, amap)
                    entry: Dict[str, Any] = {"cell": info["cell"], "value": info["display"]}
                    if info["formula"]:
                        entry["formula"] = info["formula"]
                    if info["merged_from"]:
                        entry["merged_from"] = info["merged_from"]
                    row_data[col_meta["name"]] = entry
                records.append({"excel_row": r, "is_total_row": r in total_set, "values": row_data})

            rng = f"{reg['col_from']}{sliced[0]}:{reg['col_to']}{sliced[-1]}" if sliced else reg["range"]
            return {
                "file": target.name,
                "sheet": sh,
                "table_index": idx,
                "table_title": reg["title"],
                "header_rows": reg["header_rows"],
                "columns": reg["columns"],
                "total_data_rows": len(all_data_rows),
                "shown_rows": len(records),
                "rows": records,
                "next_hint": f"Còn {len(all_data_rows) - skip - len(records)} dòng — gọi lại với offset={skip + len(records)}" if skip + len(records) < len(all_data_rows) else "Đã đọc hết dòng của bảng.",
                "evidence": _build_excel_evidence(wb, sheet=sh, cell_range=rng, section=reg["title"] or f"Bảng #{idx}"),
            }

    @tool(
        name="search_sheet_cells",
        description="Tìm kiếm ô Excel theo từ khóa không phân biệt dấu/hoa thường trên một sheet hoặc toàn bộ workbook; trả về chính xác Sheet!ColRow, tên cột tiêu đề, nhãn hàng, giá trị và công thức.",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def search_sheet_cells(file_path: str, query: str, sheet: str = "", max_results: int = 30) -> Dict[str, Any]:
        """Tìm ô khớp từ khóa trong tệp Excel.
        file_path: Đường dẫn tệp Excel
        query: Từ khóa cần tìm (hỗ trợ tiếng Việt không dấu, vd 'nhom 1', 'le van thu')
        sheet: Lọc riêng 1 sheet (bỏ trống = tìm trên mọi sheet hiển thị)
        max_results: Số kết quả tối đa (mặc định 30, tối đa 80)
        """
        target = _guard_path(file_path, allowed_roots)
        needle = fold_vi(query)
        if not needle:
            raise ValueError("query không được rỗng.")
        cap = max(1, min(int(max_results or 30), 80))

        with _WorkbookHandle(target) as wb:
            target_sheets = [wb.pick_sheet(sheet)] if sheet.strip() else [s for s in wb.sheet_names if not wb.is_hidden(s)]
            hits: List[Dict[str, Any]] = []
            for sh in target_sheets:
                max_r, max_c = wb.dimensions(sh)
                regions = wb.detect_regions(sh)
                amap = wb.merge_anchor_map(sh)
                for r in range(1, min(max_r, 3000) + 1):
                    for c in range(1, min(max_c, 60) + 1):
                        info = wb.cell_info(sh, r, c, amap)
                        hay = fold_vi(f"{info['display']} {info['formula'] or ''}")
                        if needle in hay:
                            col_name, row_label = _build_header_for_cell(wb, sh, r, c, regions)
                            hits.append({
                                "sheet": sh,
                                "cell": info["cell"],
                                "address": f"{sh}!{info['cell']}",
                                "excel_row": r,
                                "column_header": col_name,
                                "row_label": row_label,
                                "value": info["display"],
                                "formula": info["formula"],
                                "merged_from": info["merged_from"],
                            })
                            if len(hits) >= cap:
                                break
                    if len(hits) >= cap:
                        break
                if len(hits) >= cap:
                    break

            first = hits[0] if hits else None
            return {
                "file": target.name,
                "query": query,
                "found": len(hits),
                "hits": hits,
                "evidence": _build_excel_evidence(
                    wb,
                    sheet=first["sheet"] if first else (target_sheets[0] if target_sheets else None),
                    cell_range=", ".join(h["cell"] for h in hits[:8]) if hits else None,
                    section=f"Tìm '{query}'",
                    verification_status="verified" if hits else "not_found",
                ),
            }

    @tool(
        name="get_cell_details",
        description="Xem đầy đủ thông tin một ô Excel (vd 'BangPhi!C4'): giá trị gốc, giá trị hiển thị, công thức, định dạng số/%, ô gộp, tên cột tiêu đề (nhiều tầng) và nhãn hàng.",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def get_cell_details(file_path: str, cell: str, sheet: str = "") -> Dict[str, Any]:
        """Kiểm tra chi tiết một ô Excel cụ thể.
        file_path: Đường dẫn tệp Excel
        cell: Địa chỉ ô dạng 'BangPhi!C4' hoặc 'C4' (kèm tham số sheet)
        sheet: Tên sheet (bỏ trống nếu đã ghi trong cell)
        """
        target = _guard_path(file_path, allowed_roots)
        with _WorkbookHandle(target) as wb:
            sh, row, col = _parse_single_cell_arg(cell, wb, sheet)
            regions = wb.detect_regions(sh)
            info = wb.cell_info(sh, row, col)
            col_name, row_label = _build_header_for_cell(wb, sh, row, col, regions)
            return {
                "file": target.name,
                "sheet": sh,
                "address": f"{sh}!{info['cell']}",
                "excel_row": row,
                "column": info["col"],
                "column_header": col_name,
                "row_label": row_label,
                "raw_value": info["value"] if not isinstance(info["value"], (dt.date, dt.datetime)) else info["display"],
                "display_value": info["display"],
                "formula": info["formula"],
                "number_format": info["number_format"],
                "merged_range": info["merged_range"],
                "merged_from": info["merged_from"],
                "cached_missing": info["cached_missing"],
                "evidence": _build_excel_evidence(
                    wb,
                    sheet=sh,
                    cell_range=info["cell"],
                    section=f"{row_label} / {col_name}".strip(" /"),
                    raw_value=info["formula"] or info["display"],
                    normalized_value=info["display"],
                    verification_status="needs_confirmation" if info["cached_missing"] else "verified",
                ),
            }

    @tool(
        name="get_merged_cells",
        description="Liệt kê toàn bộ vùng ô gộp (merged cells) trong một worksheet Excel kèm ô neo và giá trị ô neo để tránh hiểu nhầm tiêu đề nhiều tầng hoặc cộng lặp số liệu.",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def get_merged_cells(file_path: str, sheet: str = "") -> Dict[str, Any]:
        """Liệt kê các vùng ô gộp trong worksheet.
        file_path: Đường dẫn tệp Excel
        sheet: Tên sheet (bỏ trống = sheet đầu tiên)
        """
        target = _guard_path(file_path, allowed_roots)
        with _WorkbookHandle(target) as wb:
            sh = wb.pick_sheet(sheet)
            merges = wb.merged_ranges(sh)
            amap = wb.merge_anchor_map(sh)
            items = []
            for r1, c1, r2, c2, rng in merges[:120]:
                anc = wb.cell_info(sh, r1, c1, amap)
                items.append({
                    "range": rng,
                    "anchor_cell": f"{get_column_letter(c1)}{r1}",
                    "row_span": r2 - r1 + 1,
                    "col_span": c2 - c1 + 1,
                    "value": anc["display"],
                })
            return {
                "file": target.name,
                "sheet": sh,
                "merged_count": len(merges),
                "merged_cells": items,
                "evidence": _build_excel_evidence(wb, sheet=sh, cell_range=", ".join(x["range"] for x in items[:8]) or None, section="Ô gộp"),
            }

    @tool(
        name="get_cell_formula",
        description="Đọc công thức của một ô cụ thể (vd 'BangPhi!C4') hoặc gom toàn bộ mẫu công thức theo cột trên một sheet (kèm tọa độ, tên cột, giá trị cached và tên định nghĩa).",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def get_cell_formula(file_path: str, sheet: str = "", cell: str = "") -> Dict[str, Any]:
        """Đọc công thức gốc của 1 ô hoặc toàn bộ các mẫu công thức trên sheet.
        file_path: Đường dẫn tệp Excel (.xlsx/.xlsm)
        sheet: Tên sheet (bỏ trống = sheet đầu tiên)
        cell: Tọa độ 1 ô (vd 'BangPhi!C4'); bỏ trống = liệt kê tất cả mẫu công thức trong sheet
        """
        target = _guard_path(file_path, allowed_roots)
        with _WorkbookHandle(target) as wb:
            if wb.wb_formula is None:
                return {
                    "file": target.name,
                    "warning": f"Định dạng {wb.suffix} chỉ lưu giá trị, không đọc được công thức trực tiếp — lưu thành .xlsx để xem công thức.",
                    "formulas": [],
                    "evidence": _build_excel_evidence(wb, sheet=sheet or wb.sheet_names[0], cell_range=None, verification_status="needs_confirmation"),
                }
            if cell and cell.strip():
                sh, row, col = _parse_single_cell_arg(cell, wb, sheet)
                regions = wb.detect_regions(sh)
                info = wb.cell_info(sh, row, col)
                col_name, row_label = _build_header_for_cell(wb, sh, row, col, regions)
                return {
                    "file": target.name,
                    "sheet": sh,
                    "address": f"{sh}!{info['cell']}",
                    "column_header": col_name,
                    "row_label": row_label,
                    "formula": info["formula"],
                    "cached_value": info["display"],
                    "cached_missing": info["cached_missing"],
                    "has_external_link": bool(info["formula"] and _EXTERNAL_REF_RE.search(info["formula"])),
                    "defined_names": wb.defined_names(),
                    "evidence": _build_excel_evidence(
                        wb,
                        sheet=sh,
                        cell_range=info["cell"],
                        raw_value=info["formula"] or info["display"],
                        normalized_value=info["display"],
                        verification_status="needs_confirmation" if info["cached_missing"] else "verified",
                    ),
                }

            sh = wb.pick_sheet(sheet)
            max_r, max_c = wb.dimensions(sh)
            regions = wb.detect_regions(sh)
            amap = wb.merge_anchor_map(sh)
            by_col: Dict[int, List[Dict[str, Any]]] = {}
            for r in range(1, min(max_r, 2000) + 1):
                for c in range(1, min(max_c, 60) + 1):
                    info = wb.cell_info(sh, r, c, amap)
                    if info["formula"]:
                        by_col.setdefault(c, []).append(info)

            summary = []
            for c, entries in sorted(by_col.items()):
                col_letter = get_column_letter(c)
                col_name, _ = _build_header_for_cell(wb, sh, entries[0]["row"], c, regions)
                first, last = entries[0], entries[-1]
                span = f"{col_letter}{first['row']}:{col_letter}{last['row']}" if len(entries) > 1 else first["cell"]
                summary.append({
                    "column": col_letter,
                    "column_header": col_name,
                    "range": span,
                    "formula_count": len(entries),
                    "sample_cell": first["cell"],
                    "sample_formula": first["formula"],
                    "sample_cached_value": first["display"],
                    "cached_missing_count": sum(1 for e in entries if e["cached_missing"]),
                })
            return {
                "file": target.name,
                "sheet": sh,
                "formula_column_groups": summary,
                "defined_names": wb.defined_names(),
                "evidence": _build_excel_evidence(
                    wb,
                    sheet=sh,
                    cell_range=", ".join(s["range"] for s in summary[:8]) or None,
                    section=f"Công thức sheet {sh}",
                ),
            }

    @tool(
        name="trace_formula_dependencies",
        description="Truy vết đệ quy công thức của một ô Excel qua nhiều sheet (vd BangPhi!C4 -> BangPhi!B4 + CauHinh!B2), trả về cây tham chiếu, giá trị từng ô đầu vào và cảnh báo liên kết ngoài / vòng lặp.",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def trace_formula_dependencies(file_path: str, cell: str, sheet: str = "", max_depth: int = 5) -> Dict[str, Any]:
        """Truy vết toàn bộ các ô và sheet mà một công thức tham chiếu tới.
        file_path: Đường dẫn tệp Excel (.xlsx/.xlsm)
        cell: Địa chỉ ô bắt đầu, vd 'BangPhi!C4'
        sheet: Tên sheet mặc định nếu cell chưa ghi tên sheet
        max_depth: Độ sâu truy vết tối đa (mặc định 5, tối đa 8)
        """
        target = _guard_path(file_path, allowed_roots)
        depth_limit = max(1, min(int(max_depth or 5), MAX_TRACE_DEPTH))
        with _WorkbookHandle(target) as wb:
            if wb.wb_formula is None:
                raise ValueError(f"Định dạng {wb.suffix} không hỗ trợ truy vết công thức — cần tệp .xlsx/.xlsm.")
            root_sheet, root_row, root_col = _parse_single_cell_arg(cell, wb, sheet)
            regions_cache: Dict[str, List[Dict[str, Any]]] = {}
            visited_nodes: List[Dict[str, Any]] = []
            inputs: List[Dict[str, Any]] = []
            warnings: List[str] = []
            seen_global: Set[Tuple[str, int, int]] = set()

            def get_regions(sh_name: str) -> List[Dict[str, Any]]:
                if sh_name not in regions_cache:
                    regions_cache[sh_name] = wb.detect_regions(sh_name)
                return regions_cache[sh_name]

            def walk(sh_name: str, r: int, c: int, depth: int, path_stack: Set[Tuple[str, int, int]]) -> None:
                if len(visited_nodes) >= MAX_TRACE_NODES:
                    warnings.append("Đạt giới hạn số nút truy vết — hãy hỏi riêng từng ô trung gian.")
                    return
                key = (sh_name, r, c)
                if key in path_stack:
                    warnings.append(f"Phát hiện vòng tham chiếu tại {sh_name}!{get_column_letter(c)}{r}.")
                    return
                if key in seen_global:
                    return
                seen_global.add(key)

                info = wb.cell_info(sh_name, r, c)
                col_name, row_label = _build_header_for_cell(wb, sh_name, r, c, get_regions(sh_name))
                addr = f"{sh_name}!{info['cell']}"
                node = {
                    "address": addr,
                    "column_header": col_name,
                    "row_label": row_label,
                    "formula": info["formula"],
                    "value": info["display"],
                    "cached_missing": info["cached_missing"],
                    "references": [],
                }
                visited_nodes.append(node)

                if not info["formula"]:
                    inputs.append({
                        "address": addr,
                        "column_header": col_name,
                        "row_label": row_label,
                        "value": info["display"],
                        "number_format": info["number_format"],
                    })
                    return

                if _EXTERNAL_REF_RE.search(info["formula"]):
                    warnings.append(f"Ô {addr} tham chiếu tệp ngoài — không mở tệp ngoài theo chính sách an toàn.")

                if depth >= depth_limit:
                    warnings.append(f"Đạt độ sâu tối đa tại {addr}.")
                    return

                next_stack = path_stack | {key}
                for m in _CELL_REF_RE.finditer(info["formula"]):
                    if m.group("c1"):
                        ref_sh_raw = (m.group("qsheet") or m.group("sheet") or "").replace("''", "'")
                        c1_s, r1_s, c2_s, r2_s = m.group("c1"), m.group("r1"), m.group("c2"), m.group("r2")
                        try:
                            ref_sh = wb.pick_sheet(ref_sh_raw)
                        except ValueError:
                            warnings.append(f"Không tìm thấy sheet '{ref_sh_raw}' được tham chiếu từ {addr}.")
                            continue
                    else:
                        ref_sh = sh_name
                        c1_s, r1_s, c2_s, r2_s = m.group("lc1"), m.group("lr1"), m.group("lc2"), m.group("lr2")

                    c1_i, r1_i = column_index_from_string(c1_s.upper()), int(r1_s)
                    if c2_s and r2_s:
                        rng_ref = f"{ref_sh}!{c1_s.upper()}{r1_i}:{c2_s.upper()}{int(r2_s)}"
                        node["references"].append(rng_ref)
                        inputs.append({"address": rng_ref, "type": "range", "note": "Vùng tham chiếu"})
                    else:
                        cell_ref = f"{ref_sh}!{c1_s.upper()}{r1_i}"
                        node["references"].append(cell_ref)
                        walk(ref_sh, r1_i, c1_i, depth + 1, next_stack)

            walk(root_sheet, root_row, root_col, 0, set())
            root_addr = f"{root_sheet}!{get_column_letter(root_col)}{root_row}"
            return {
                "file": target.name,
                "root": root_addr,
                "nodes": visited_nodes,
                "input_cells": inputs,
                "warnings": list(dict.fromkeys(warnings)),
                "evidence": _build_excel_evidence(
                    wb,
                    sheet=root_sheet,
                    cell_range=f"{get_column_letter(root_col)}{root_row}",
                    section=f"Truy vết công thức {root_addr}",
                    raw_value=visited_nodes[0]["formula"] if visited_nodes else None,
                    normalized_value=visited_nodes[0]["value"] if visited_nodes else None,
                    verification_status="needs_confirmation" if warnings else "verified",
                ),
            }

    @tool(
        name="find_matching_rows",
        description="Lọc các dòng trong bảng Excel theo điều kiện cấu trúc filters=[{col, op, value}] (op: =, !=, contains, not_contains, >, >=, <, <=, empty, not_empty), trả về số dòng Excel và tọa độ ô chính xác.",
        parameters={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Đường dẫn tệp Excel"},
                "sheet": {"type": "string", "description": "Tên sheet (bỏ trống = sheet đầu tiên)"},
                "table_index": {"type": "integer", "description": "Số thứ tự bảng trong sheet (mặc định 1)"},
                "filters": {
                    "type": "array",
                    "description": "Danh sách điều kiện lọc: [{col, op, value}]",
                    "items": {
                        "type": "object",
                        "properties": {
                            "col": {"type": "string", "description": "Tên cột tiêu đề hoặc chữ cột (vd 'B', 'Họ tên')"},
                            "op": {"type": "string", "enum": ["=", "!=", "contains", "not_contains", ">", ">=", "<", "<=", "empty", "not_empty"]},
                            "value": {"type": "string", "description": "Giá trị so sánh"},
                        },
                        "required": ["col", "op"],
                    },
                },
                "limit": {"type": "integer", "description": "Số dòng tối đa trả về (mặc định 50)"},
            },
            "required": ["file_path", "filters"],
            "additionalProperties": False,
        },
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def find_matching_rows(
        file_path: str,
        filters: List[Dict[str, Any]],
        sheet: str = "",
        table_index: int = 1,
        limit: int = 50,
    ) -> Dict[str, Any]:
        target = _guard_path(file_path, allowed_roots)
        cap = max(1, min(int(limit or 50), 100))
        with _WorkbookHandle(target) as wb:
            sh = wb.pick_sheet(sheet)
            regions = wb.detect_regions(sh)
            if not regions:
                raise ValueError(f"Sheet '{sh}' không có dữ liệu bảng.")
            idx = max(1, int(table_index or 1))
            if idx > len(regions):
                raise ValueError(f"Sheet '{sh}' chỉ có {len(regions)} bảng.")
            reg = regions[idx - 1]
            c1 = column_index_from_string(reg["col_from"])
            col_lookup = {col["col"].upper(): (c1 + i, col["name"]) for i, col in enumerate(reg["columns"])}

            def resolve_col(col_spec: str) -> Tuple[int, str]:
                s = str(col_spec or "").strip()
                if s.upper() in col_lookup:
                    return col_lookup[s.upper()]
                fs = fold_vi(s)
                exact = [(c1 + i, col["name"]) for i, col in enumerate(reg["columns"]) if fold_vi(col["name"]) == fs]
                if len(exact) == 1:
                    return exact[0]
                partial = [(c1 + i, col["name"]) for i, col in enumerate(reg["columns"]) if fs and fs in fold_vi(col["name"])]
                if len(partial) == 1:
                    return partial[0]
                raise ValueError(f"Không xác định được duy nhất cột '{col_spec}'. Các cột: {[c['name'] for c in reg['columns']]}")

            resolved_filters = [(resolve_col(f["col"]), f["op"], f.get("value", "")) for f in filters]
            amap = wb.merge_anchor_map(sh)
            start_r = reg["data_row_from"] or reg["row_from"]
            matched = []
            for r in range(start_r, reg["row_to"] + 1):
                ok = True
                for (c_idx, _), op, target_val in resolved_filters:
                    info = wb.cell_info(sh, r, c_idx, amap)
                    disp = info["display"]
                    if op == "empty":
                        ok = disp == ""
                    elif op == "not_empty":
                        ok = disp != ""
                    elif op == "contains":
                        ok = fold_vi(target_val) in fold_vi(disp)
                    elif op == "not_contains":
                        ok = fold_vi(target_val) not in fold_vi(disp)
                    else:
                        n_left = _parse_num(info["value"] if info["value"] is not None else disp)
                        n_right = _parse_num(target_val)
                        if n_left is not None and n_right is not None:
                            ok = {"=": n_left == n_right, "!=": n_left != n_right, ">": n_left > n_right, ">=": n_left >= n_right, "<": n_left < n_right, "<=": n_left <= n_right}[op]
                        else:
                            fl, fr = fold_vi(disp), fold_vi(target_val)
                            ok = {"=": fl == fr, "!=": fl != fr, ">": fl > fr, ">=": fl >= fr, "<": fl < fr, "<=": fl <= fr}[op]
                    if not ok:
                        break
                if ok:
                    row_vals = {}
                    for i, col_meta in enumerate(reg["columns"]):
                        ci = wb.cell_info(sh, r, c1 + i, amap)
                        row_vals[col_meta["name"]] = {"cell": ci["cell"], "value": ci["display"], "formula": ci["formula"]}
                    matched.append({"excel_row": r, "values": row_vals})
                    if len(matched) >= cap:
                        break

            rng_matched = f"{reg['col_from']}{matched[0]['excel_row']}:{reg['col_to']}{matched[-1]['excel_row']}" if matched else reg["range"]
            return {
                "file": target.name,
                "sheet": sh,
                "matched_count": len(matched),
                "rows": matched,
                "evidence": _build_excel_evidence(
                    wb,
                    sheet=sh,
                    cell_range=rng_matched,
                    section=f"Lọc bảng #{idx}",
                    verification_status="verified" if matched else "not_found",
                ),
            }

    @tool(
        name="compare_worksheet_tables",
        description="Đối chiếu hai bảng Excel (hai sheet hoặc hai tệp khác nhau, vd bảng phí cũ và tái tục) theo cột khóa, chỉ rõ dòng thêm mới, bị xóa hoặc lệch giá trị kèm tọa độ ô hai bên.",
        category="excel",
        risk=RISK_READ,
        parallel=True,
    )
    def compare_worksheet_tables(
        file_path_a: str,
        file_path_b: str = "",
        sheet_a: str = "",
        sheet_b: str = "",
        key_column: str = "",
    ) -> Dict[str, Any]:
        """So sánh hai bảng Excel theo cột khóa.
        file_path_a: Đường dẫn tệp Excel thứ nhất (bản gốc / cũ)
        file_path_b: Đường dẫn tệp Excel thứ hai (bỏ trống = so hai sheet trong cùng tệp A)
        sheet_a: Tên sheet của bảng A
        sheet_b: Tên sheet của bảng B
        key_column: Tên cột khóa để ghép dòng (bỏ trống = cột đầu tiên của mỗi bảng)
        """
        path_a = _guard_path(file_path_a, allowed_roots)
        path_b = _guard_path(file_path_b, allowed_roots) if (file_path_b or "").strip() else path_a

        def extract_map(path: Path, sh_name: str) -> Tuple[str, Dict[str, Dict[str, Any]], List[str], Dict[str, Any]]:
            with _WorkbookHandle(path) as wb:
                sh = wb.pick_sheet(sh_name)
                regions = wb.detect_regions(sh)
                if not regions:
                    raise ValueError(f"Sheet '{sh}' trong {path.name} không có bảng dữ liệu.")
                reg = regions[0]
                c1 = column_index_from_string(reg["col_from"])
                cols = reg["columns"]
                if key_column.strip():
                    fk = fold_vi(key_column)
                    key_idx = next((i for i, col in enumerate(cols) if fk in fold_vi(col["name"])), 0)
                else:
                    key_idx = 0
                amap = wb.merge_anchor_map(sh)
                start_r = reg["data_row_from"] or reg["row_from"]
                table_map: Dict[str, Dict[str, Any]] = {}
                for r in range(start_r, reg["row_to"] + 1):
                    if r in set(reg["total_rows"]):
                        continue
                    k_val = wb.cell_info(sh, r, c1 + key_idx, amap)["display"]
                    if not k_val:
                        continue
                    k_norm = fold_vi(k_val)
                    row_cells = {}
                    for i, col in enumerate(cols):
                        ci = wb.cell_info(sh, r, c1 + i, amap)
                        row_cells[col["name"]] = {"cell": f"{sh}!{ci['cell']}", "value": ci["display"]}
                    table_map[k_norm] = {"key_display": k_val, "excel_row": r, "cells": row_cells}
                ev = _build_excel_evidence(wb, sheet=sh, cell_range=reg["range"], section=f"So sánh bảng {sh}")
                return sh, table_map, [c["name"] for c in cols], ev

        sh_a, map_a, cols_a, ev_a = extract_map(path_a, sheet_a)
        sh_b, map_b, cols_b, ev_b = extract_map(path_b, sheet_b)

        added, removed, changed = [], [], []
        for k, row_b in map_b.items():
            if k not in map_a:
                added.append({"key": row_b["key_display"], "row_b": row_b["excel_row"], "cells_b": row_b["cells"]})
        for k, row_a in map_a.items():
            if k not in map_b:
                removed.append({"key": row_a["key_display"], "row_a": row_a["excel_row"], "cells_a": row_a["cells"]})
                continue
            row_b = map_b[k]
            diffs = []
            for cname in cols_a:
                if cname not in row_b["cells"]:
                    continue
                va = row_a["cells"][cname]
                vb = row_b["cells"][cname]
                if fold_vi(va["value"]) != fold_vi(vb["value"]):
                    diffs.append({"column": cname, "a": va, "b": vb})
            if diffs:
                changed.append({"key": row_a["key_display"], "row_a": row_a["excel_row"], "row_b": row_b["excel_row"], "diffs": diffs})

        return {
            "table_a": {"file": path_a.name, "sheet": sh_a, "rows": len(map_a)},
            "table_b": {"file": path_b.name, "sheet": sh_b, "rows": len(map_b)},
            "added_count": len(added),
            "removed_count": len(removed),
            "changed_count": len(changed),
            "added": added[:30],
            "removed": removed[:30],
            "changed": changed[:40],
            "evidence": [ev_a, ev_b],
        }

    return [
        list_workbook_sheets,
        describe_worksheet,
        detect_table_regions,
        read_sheet_range,
        read_table_rows,
        search_sheet_cells,
        get_cell_details,
        get_merged_cells,
        get_cell_formula,
        trace_formula_dependencies,
        find_matching_rows,
        compare_worksheet_tables,
    ]
