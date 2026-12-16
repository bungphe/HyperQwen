"""Chuẩn hóa Tool, JSON Schema validation, phân quyền allowlist, timeout và audit cho Qwen3.8 offline."""

from __future__ import annotations

import inspect
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple, Union, get_args, get_origin, get_type_hints

RISK_READ = "read"
RISK_WRITE = "write"
RISK_EXEC = "exec"

DEFAULT_TOOL_TIMEOUT_S = 60.0
DEFAULT_MAX_RESULT_CHARS = 24_000

_SECRET_KEYS = ("api_key", "password", "passwd", "secret", "token", "authorization", "cookie")


@dataclass
class ToolAuditEvent:
    tool_name: str
    arguments: Dict[str, Any]
    status: str  # SUCCEEDED | FAILED | DENIED | TIMEOUT
    error_code: Optional[str] = None
    elapsed_ms: int = 0
    result_chars: int = 0
    evidence_count: int = 0


def _sanitize_args(args: Dict[str, Any]) -> Dict[str, Any]:
    """Che giá trị bí mật / trường quá dài trước khi ghi audit log."""
    out: Dict[str, Any] = {}
    for k, v in (args or {}).items():
        if any(sk in str(k).lower() for sk in _SECRET_KEYS):
            out[k] = "***REDACTED***"
        elif isinstance(v, str) and len(v) > 240:
            out[k] = v[:240] + f"…({len(v)} chars)"
        else:
            out[k] = v
    return out


def _pytype_to_schema(t: Any) -> Dict[str, Any]:
    origin = get_origin(t)
    if origin is Union:
        args = [a for a in get_args(t) if a is not type(None)]
        if args:
            return _pytype_to_schema(args[0])
    if origin in (list, List):
        inner = get_args(t)
        item_schema = _pytype_to_schema(inner[0]) if inner else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if origin in (dict, Dict):
        return {"type": "object"}
    if t is bool:
        return {"type": "boolean"}
    if t is int:
        return {"type": "integer"}
    if t is float:
        return {"type": "number"}
    if t is str:
        return {"type": "string"}
    if t in (list, List):
        return {"type": "array", "items": {"type": "string"}}
    if t in (dict, Dict):
        return {"type": "object"}
    return {"type": "string"}


def _parse_docstring_params(doc: str) -> Dict[str, str]:
    """Đọc mô tả tham số từ docstring (dạng `param_name: mô tả` hoặc `:param x: ...`)."""
    descs: Dict[str, str] = {}
    for line in (doc or "").splitlines():
        m = re.match(r"^\s*(?::param\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\([^)]*\))?\s*:\s*(.+)$", line)
        if m:
            descs[m.group(1)] = m.group(2).strip()
    return descs


def validate_and_coerce_arguments(
    schema: Dict[str, Any],
    arguments: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Kiểm tra JSON Schema đầu vào (strict-safe cho vLLM qwen3_coder) và ép kiểu an toàn khi rõ nghĩa."""
    if not isinstance(arguments, dict):
        return None, "Tham số phải là JSON object hợp lệ."

    props = schema.get("properties") or {}
    required = schema.get("required") or []
    additional = schema.get("additionalProperties", True)

    missing = [req for req in required if req not in arguments or arguments[req] is None]
    if missing:
        return None, f"Thiếu tham số bắt buộc: {', '.join(missing)}."

    if additional is False:
        unknown = [k for k in arguments if k not in props]
        if unknown:
            return None, f"Tham số không hợp lệ: {', '.join(unknown)}. Các tham số được phép: {', '.join(props.keys())}."

    cleaned: Dict[str, Any] = {}
    for key, val in arguments.items():
        if key not in props:
            # Bỏ qua tham số lạ không nằm trong chữ ký hàm để tránh TypeError khó hiểu
            continue
        spec = props[key]
        if val is None:
            cleaned[key] = None
            continue
        expected = spec.get("type")
        types = expected if isinstance(expected, list) else ([expected] if expected else [])

        coerced, err = _coerce_value(key, val, types, spec)
        if err:
            return None, err
        if "enum" in spec and coerced not in spec["enum"]:
            return None, f"Tham số '{key}'='{coerced}' không nằm trong danh sách cho phép {spec['enum']}."
        cleaned[key] = coerced

    return cleaned, None


def _coerce_value(key: str, val: Any, types: List[str], spec: Dict[str, Any]) -> Tuple[Any, Optional[str]]:
    if not types:
        return val, None
    if "boolean" in types:
        if isinstance(val, bool):
            return val, None
        if isinstance(val, str) and val.strip().lower() in ("true", "false", "1", "0"):
            return val.strip().lower() in ("true", "1"), None
    if "integer" in types:
        if isinstance(val, int) and not isinstance(val, bool):
            return val, None
        if isinstance(val, float) and val.is_integer():
            return int(val), None
        if isinstance(val, str) and re.fullmatch(r"\s*-?\d+\s*", val):
            return int(val.strip()), None
    if "number" in types:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val), None
        if isinstance(val, str):
            try:
                return float(val.strip().replace(",", ".")), None
            except ValueError:
                pass
    if "string" in types:
        if isinstance(val, str):
            return val, None
        if isinstance(val, (int, float, bool)):
            return str(val), None
    if "array" in types:
        if isinstance(val, list):
            return val, None
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, list):
                    return parsed, None
            except json.JSONDecodeError:
                pass
    if "object" in types:
        if isinstance(val, dict):
            return val, None
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, dict):
                    return parsed, None
            except json.JSONDecodeError:
                pass
    return val, f"Tham số '{key}' cần kiểu {'/'.join(types)}, nhưng nhận {type(val).__name__}."


class Tool:
    def __init__(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        func: Callable[..., Any],
        *,
        risk: str = RISK_READ,
        category: str = "general",
        parallel: bool = True,
        timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
        max_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
        output_schema: Optional[Dict[str, Any]] = None,
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.func = func
        self.risk = risk
        self.category = category
        self.parallel = bool(parallel and risk == RISK_READ)
        self.timeout_s = float(timeout_s)
        self.max_result_chars = int(max_result_chars)
        self.output_schema = output_schema

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def execute(self, **kwargs: Any) -> Any:
        return self.func(**kwargs)


def tool(
    name: Optional[str] = None,
    description: Optional[str] = None,
    *,
    parameters: Optional[Dict[str, Any]] = None,
    risk: str = RISK_READ,
    category: str = "general",
    parallel: bool = True,
    timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
    max_result_chars: int = DEFAULT_MAX_RESULT_CHARS,
    output_schema: Optional[Dict[str, Any]] = None,
):
    """Decorator chuyển hàm Python thành Tool có JSON Schema chuẩn (hỗ trợ override schema chi tiết)."""

    def decorator(fn: Callable[..., Any]) -> Tool:
        tool_name = name or fn.__name__
        raw_doc = (inspect.getdoc(fn) or "").strip()
        tool_desc = description or (raw_doc.splitlines()[0] if raw_doc else f"Execute {tool_name}")

        if parameters is not None:
            parameters_schema = parameters
        else:
            sig = inspect.signature(fn)
            try:
                type_hints = get_type_hints(fn) if hasattr(fn, "__annotations__") else {}
            except Exception:
                type_hints = {}
            param_docs = _parse_docstring_params(raw_doc)

            properties: Dict[str, Any] = {}
            required: List[str] = []

            for param_name, param in sig.parameters.items():
                if param_name in ("self", "cls"):
                    continue
                param_type = type_hints.get(param_name, str)
                prop = _pytype_to_schema(param_type)
                prop["description"] = param_docs.get(param_name) or f"Tham số '{param_name}'"
                properties[param_name] = prop
                if param.default is inspect.Parameter.empty:
                    required.append(param_name)

            parameters_schema = {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            }

        return Tool(
            name=tool_name,
            description=tool_desc,
            parameters=parameters_schema,
            func=fn,
            risk=risk,
            category=category,
            parallel=parallel,
            timeout_s=timeout_s,
            max_result_chars=max_result_chars,
            output_schema=output_schema,
        )

    return decorator


class ToolRegistry:
    """Sổ đăng ký công cụ có kiểm soát allowlist, phân quyền chỉ-đọc, kiểm schema, timeout, cắt gọn có phân trang và audit."""

    def __init__(
        self,
        tools: Optional[List[Tool]] = None,
        *,
        allowlist: Optional[Iterable[str]] = None,
        read_only: bool = True,
        scope_guard: Optional[Callable[[Tool, Dict[str, Any]], Optional[str]]] = None,
        on_audit: Optional[Callable[[ToolAuditEvent], None]] = None,
    ):
        self._tools: Dict[str, Tool] = {}
        self.allowlist: Optional[Set[str]] = set(allowlist) if allowlist is not None else None
        self.read_only = read_only
        self.scope_guard = scope_guard
        self.on_audit = on_audit
        self.audit_log: List[ToolAuditEvent] = []
        if tools:
            for t in tools:
                self.register(t)

    def register(self, t: Tool) -> None:
        self._tools[t.name] = t

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def is_allowed(self, tool_obj: Tool) -> Tuple[bool, Optional[str]]:
        if self.allowlist is not None and tool_obj.name not in self.allowlist:
            return False, f"Công cụ '{tool_obj.name}' không nằm trong danh sách được phép (allowlist)."
        if self.read_only and tool_obj.risk != RISK_READ:
            return False, f"Chế độ chỉ đọc không cho phép gọi công cụ rủi ro '{tool_obj.risk}' ({tool_obj.name})."
        return True, None

    def to_openai_tools(self, only_names: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
        selected = set(only_names) if only_names is not None else None
        schemas: List[Dict[str, Any]] = []
        for t in self._tools.values():
            if selected is not None and t.name not in selected:
                continue
            ok, _ = self.is_allowed(t)
            if ok:
                schemas.append(t.to_openai_schema())
        return schemas

    def _record_audit(self, event: ToolAuditEvent) -> None:
        self.audit_log.append(event)
        if self.on_audit:
            try:
                self.on_audit(event)
            except Exception:
                pass

    def _error_payload(self, code: str, message: str, *, tool_name: str, recoverable: bool = True) -> str:
        return json.dumps(
            {
                "status": "FAILED",
                "error_code": code,
                "tool": tool_name,
                "recoverable": recoverable,
                "error": message,
                "note": "Đây là lỗi công cụ / tham số — KHÔNG được đánh đồng với việc không tồn tại dữ liệu nghiệp vụ.",
            },
            ensure_ascii=False,
        )

    def execute(
        self,
        name: str,
        arguments: Any,
        *,
        parse_error: Optional[str] = None,
        evidence_collector: Optional[Any] = None,
    ) -> str:
        t0 = time.monotonic()
        t = self.get(name)
        if not t:
            available = [k for k, v in self._tools.items() if self.is_allowed(v)[0]]
            msg = f"Không có công cụ '{name}'. Các công cụ khả dụng: {', '.join(available[:25])}."
            self._record_audit(ToolAuditEvent(name, _sanitize_args(arguments if isinstance(arguments, dict) else {}), "FAILED", "VAL-TOOL-UNKNOWN"))
            return self._error_payload("VAL-TOOL-UNKNOWN", msg, tool_name=name)

        ok, deny_reason = self.is_allowed(t)
        if not ok:
            self._record_audit(ToolAuditEvent(name, _sanitize_args(arguments if isinstance(arguments, dict) else {}), "DENIED", "PERM-TOOL-DENIED"))
            return self._error_payload("PERM-TOOL-DENIED", deny_reason or "Bị từ chối quyền.", tool_name=name, recoverable=False)

        if parse_error:
            self._record_audit(ToolAuditEvent(name, {}, "FAILED", "VAL-TOOL-JSON"))
            return self._error_payload(
                "VAL-TOOL-JSON",
                f"Tham số JSON của '{name}' bị lỗi cú pháp ({parse_error}). Hãy truyền lại đúng JSON theo schema.",
                tool_name=name,
            )

        validated, val_err = validate_and_coerce_arguments(t.parameters, arguments)
        if val_err or validated is None:
            self._record_audit(ToolAuditEvent(name, _sanitize_args(arguments if isinstance(arguments, dict) else {}), "FAILED", "VAL-TOOL-SCHEMA"))
            return self._error_payload("VAL-TOOL-SCHEMA", val_err or "Tham số không khớp schema.", tool_name=name)

        if self.scope_guard is not None:
            scope_err = self.scope_guard(t, validated)
            if scope_err:
                self._record_audit(ToolAuditEvent(name, _sanitize_args(validated), "DENIED", "PERM-SCOPE-DENIED"))
                return self._error_payload("PERM-SCOPE-DENIED", scope_err, tool_name=name, recoverable=False)

        # Thực thi với giới hạn thời gian theo công cụ
        try:
            result = self._run_with_timeout(t, validated)
        except FuturesTimeoutError:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            self._record_audit(ToolAuditEvent(name, _sanitize_args(validated), "TIMEOUT", "TOOL-TIMEOUT", elapsed_ms))
            return self._error_payload(
                "TOOL-TIMEOUT",
                f"Công cụ '{name}' vượt quá thời gian chờ {t.timeout_s:.0f}s. Hãy thu hẹp phạm vi (ví dụ chọn đúng trang/sheet/khoảng dòng) hoặc báo lỗi công cụ cho cán bộ.",
                tool_name=name,
            )
        except PermissionError as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            self._record_audit(ToolAuditEvent(name, _sanitize_args(validated), "DENIED", "PERM-ACCESS-DENIED", elapsed_ms))
            return self._error_payload("PERM-ACCESS-DENIED", str(exc), tool_name=name, recoverable=False)
        except FileNotFoundError as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            self._record_audit(ToolAuditEvent(name, _sanitize_args(validated), "FAILED", "DOC-NOT-FOUND", elapsed_ms))
            return self._error_payload("DOC-NOT-FOUND", str(exc), tool_name=name)
        except ValueError as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            self._record_audit(ToolAuditEvent(name, _sanitize_args(validated), "FAILED", "VAL-TOOL-INPUT", elapsed_ms))
            return self._error_payload("VAL-TOOL-INPUT", str(exc), tool_name=name)
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            self._record_audit(ToolAuditEvent(name, _sanitize_args(validated), "FAILED", "SYS-EXECUTION-FAILED", elapsed_ms))
            # Không trả stack trace nội bộ cho model
            return self._error_payload(
                "SYS-EXECUTION-FAILED",
                f"Công cụ '{name}' gặp lỗi xử lý ({type(exc).__name__}): {str(exc)[:300]}",
                tool_name=name,
            )

        ev_count = 0
        if evidence_collector is not None and isinstance(result, dict):
            ev = result.get("evidence")
            if isinstance(ev, dict):
                ref = evidence_collector.add_dict(ev)
                result = {**result, "evidence_ref": ref}
                ev_count = 1
            elif isinstance(ev, list):
                refs = [evidence_collector.add_dict(item) for item in ev if isinstance(item, dict)]
                if refs:
                    result = {**result, "evidence_refs": refs}
                    ev_count = len(refs)

        if isinstance(result, (dict, list, int, float, bool)):
            serialized = json.dumps(result, ensure_ascii=False)
        else:
            serialized = str(result)

        if len(serialized) > t.max_result_chars:
            keep = t.max_result_chars
            serialized = (
                serialized[:keep]
                + f"\n…[KẾT QUẢ BỊ CẮT BỚT tại {keep:,}/{len(serialized):,} ký tự — hãy thu hẹp phạm vi (page/sheet/row_from/row_to/offset) để đọc tiếp phần còn lại.]"
            )

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        self._record_audit(ToolAuditEvent(name, _sanitize_args(validated), "SUCCEEDED", None, elapsed_ms, len(serialized), ev_count))
        return serialized

    @staticmethod
    def _run_with_timeout(t: Tool, validated: Dict[str, Any]) -> Any:
        if t.timeout_s <= 0:
            return t.execute(**validated)
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(t.execute, **validated)
        try:
            return future.result(timeout=t.timeout_s)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
