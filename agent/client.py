"""Client OpenAI-compatible tối ưu cho Qwen3.8-27B offline (vLLM + qwen3_coder + qwen-gateway).

Nâng cấp chính:
- Đọc VLLM_API_KEY từ biến môi trường (không hardcode secret khi triển khai production).
- Khắc phục xung đột enable_thinking=False với reasoning_effort="medium" của máy chủ vLLM.
- Hỗ trợ header X-Client (chuẩn qwen-gateway :18021), ensure_ascii=False cho tiếng Việt, /v1/models discovery.
- Retry có giới hạn trên lỗi tạm thời (502/503/504/429/đứt kết nối) và hỗ trợ hủy (cancel_event).
- Bắt lỗi JSON tham số công cụ (parse_error) thay vì âm thầm ép thành {}.
- Bộ phân tích dự phòng XML <tool_call><function=...> có kiểm soát khi inference server không tách tool_calls.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Union

TRANSIENT_HTTP_CODES = {429, 502, 503, 504}
DEFAULT_MAX_RETRIES = 2
RETRY_BASE_S = 1.0
RETRY_MAX_WAIT_S = 15.0

_XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_XML_FUNCTION_RE = re.compile(r"<function\s*=\s*([^>\s]+)\s*>(.*?)</function>", re.DOTALL | re.IGNORECASE)
_XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)
_STRAY_TOOL_TAG_RE = re.compile(
    r"<tool_call>.*?</tool_call>|<(?:/)?(?:tool_call|function|parameter|invoke)\b[^>]*>",
    re.DOTALL | re.IGNORECASE,
)


def _resolve_api_key(explicit_key: Optional[str]) -> str:
    if explicit_key is not None and explicit_key.strip():
        return explicit_key.strip()
    for name in ("VLLM_API_KEY", "QWEN_API_KEY"):
        val = os.getenv(name, "").strip()
        if val:
            return val
    # Fallback đọc .env cục bộ của repo khi chạy CLI nội bộ (không hardcode secret trong mã nguồn)
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if env_file.is_file():
        try:
            for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = line.strip()
                if stripped.startswith("VLLM_API_KEY="):
                    return stripped.split("=", 1)[1].strip().strip("'\"")
        except OSError:
            pass
    return ""


def strip_tool_call_markup(text: str) -> str:
    """Loại bỏ thẻ XML <tool_call>/<function>/<parameter> bị lọt ra content."""
    if not text:
        return ""
    return _STRAY_TOOL_TAG_RE.sub("", text).strip()


def parse_fallback_xml_tool_calls(content: str) -> List["ToolCall"]:
    """Dự phòng có kiểm soát: bóc <tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>
    khi inference server trả tool call nằm trong content thay vì trường tool_calls."""
    if not content or "<function=" not in content:
        return []
    blocks = _XML_TOOL_CALL_RE.findall(content) or [content]
    parsed: List[ToolCall] = []
    for block in blocks:
        for fn_match in _XML_FUNCTION_RE.finditer(block):
            fn_name = fn_match.group(1).strip().strip("\"'")
            fn_body = fn_match.group(2)
            args: Dict[str, Any] = {}
            for pm in _XML_PARAM_RE.finditer(fn_body):
                p_name = pm.group(1).strip().strip("\"'")
                raw_val = pm.group(2).strip()
                try:
                    args[p_name] = json.loads(raw_val)
                except json.JSONDecodeError:
                    args[p_name] = raw_val
            raw_json = json.dumps(args, ensure_ascii=False)
            parsed.append(
                ToolCall(
                    id=f"call_xml_{len(parsed) + 1}",
                    name=fn_name,
                    arguments=args,
                    raw_arguments=raw_json,
                )
            )
    return parsed


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]
    raw_arguments: str
    parse_error: Optional[str] = None


@dataclass
class Message:
    role: str
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

    def to_dict(self, *, include_reasoning: bool = False) -> Dict[str, Any]:
        d: Dict[str, Any] = {"role": self.role}
        if self.content is not None:
            d["content"] = self.content
        if include_reasoning and self.reasoning_content:
            d["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.raw_arguments
                        if isinstance(tc.raw_arguments, str)
                        else json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in self.tool_calls
            ]
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        return d


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ChatResponse:
    content: str
    reasoning_content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency: float = 0.0
    throughput: float = 0.0
    finish_reason: str = ""
    fallback_parsed: bool = False


class QwenClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 180,
        *,
        client_id: str = "qwen38-agent",
        max_retries: int = DEFAULT_MAX_RETRIES,
        enable_xml_fallback: bool = True,
    ):
        self.base_url = (base_url or os.getenv("QWEN_API_URL") or "http://127.0.0.1:18020/v1").rstrip("/")
        self.api_key = _resolve_api_key(api_key)
        self.model = model or os.getenv("QWEN_MODEL") or "qwen3.8-27b"
        self.timeout = int(timeout)
        self.client_id = (client_id or "qwen38-agent")[:64]
        self.max_retries = max(0, int(max_retries))
        self.enable_xml_fallback = bool(enable_xml_fallback)

    def _headers(self, accept: str = "application/json") -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": accept,
            "X-Client": self.client_id,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def list_models(self, timeout: float = 5.0) -> List[Dict[str, Any]]:
        req = urllib.request.Request(f"{self.base_url}/models", headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return list(data.get("data") or [])

    def max_model_len(self, default: int = 100_000) -> int:
        try:
            models = self.list_models(timeout=5.0)
            chosen = next((m for m in models if m.get("id") == self.model), models[0] if models else {})
            val = int(chosen.get("max_model_len") or 0)
            return val if val > 0 else default
        except Exception:
            return default

    def _build_payload(
        self,
        messages: List[Union[Dict[str, Any], Message]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = "auto",
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        stream: bool = False,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        thinking_token_budget: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        formatted_messages = [
            msg.to_dict(include_reasoning=False) if isinstance(msg, Message) else msg
            for msg in messages
        ]

        thinking_off = (enable_thinking is False) or (reasoning_effort == "none")

        if temperature is None:
            temperature = 0.0 if thinking_off else 0.6
        if presence_penalty is None:
            presence_penalty = 0.0 if thinking_off else 0.5
        if thinking_off:
            # Gửi tường minh giá trị trung tính để chặn mặc định phía server (vd: top_p=0.95 / presence_penalty=1.5).
            if top_p is None:
                top_p = 1.0
            if frequency_penalty is None:
                frequency_penalty = 0.0
            if repetition_penalty is None:
                repetition_penalty = 1.0
        else:
            if top_p is None:
                top_p = 0.95
            if top_k is None:
                top_k = 20

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": formatted_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if presence_penalty is not None:
            payload["presence_penalty"] = presence_penalty
        if frequency_penalty is not None:
            payload["frequency_penalty"] = frequency_penalty
        if repetition_penalty is not None:
            payload["repetition_penalty"] = repetition_penalty
        if seed is not None:
            payload["seed"] = seed
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k

        # Khi tool_choice == "none": không gửi tools để tránh máy chủ ép sinh XML tool_call ở lượt chốt.
        if tools and tool_choice != "none":
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"

        if response_format:
            payload["response_format"] = response_format

        chat_template_kwargs: Dict[str, Any] = {}
        if thinking_off:
            # Gửi enable_thinking=False và KHÔNG kèm reasoning_effort="medium" (tránh xung đột mặc định của server!)
            chat_template_kwargs["enable_thinking"] = False
        else:
            if enable_thinking is not None:
                chat_template_kwargs["enable_thinking"] = enable_thinking
            if reasoning_effort is not None and reasoning_effort != "none":
                payload["reasoning_effort"] = reasoning_effort
                chat_template_kwargs["reasoning_effort"] = reasoning_effort
            if thinking_token_budget is None and max_tokens >= 1024:
                payload["thinking_token_budget"] = min(2048, max(512, max_tokens // 2))
            elif thinking_token_budget is not None and thinking_token_budget > 0:
                payload["thinking_token_budget"] = thinking_token_budget

        if extra_body:
            for k, v in extra_body.items():
                if k == "chat_template_kwargs" and isinstance(v, dict):
                    chat_template_kwargs = {**chat_template_kwargs, **v}
                else:
                    payload[k] = v

        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs

        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        return payload

    def chat(
        self,
        messages: List[Union[Dict[str, Any], Message]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = "auto",
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        stream: bool = False,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        thinking_token_budget: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
        on_delta: Optional[Callable[[str], None]] = None,
    ) -> Union[ChatResponse, Generator[Dict[str, Any], None, None]]:
        """Gửi yêu cầu chat completion với kiểm soát thinking, retry, hủy tác vụ và streaming."""
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Yêu cầu đã bị hủy trước khi gọi Qwen3.8.")

        use_stream = bool(stream or on_delta is not None)
        payload = self._build_payload(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=use_stream,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            repetition_penalty=repetition_penalty,
            seed=seed,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            thinking_token_budget=thinking_token_budget,
            response_format=response_format,
            extra_body=extra_body,
        )
        headers = self._headers("text/event-stream" if use_stream else "application/json")
        url = f"{self.base_url}/chat/completions"
        allow_fallback = bool(self.enable_xml_fallback and tools and tool_choice != "none")

        if on_delta is not None:
            return self._stream_collect(url, payload, headers, on_delta, cancel_event, allow_fallback)
        if stream:
            return self._stream_request(url, payload, headers, cancel_event)
        return self._sync_request(url, payload, headers, cancel_event, allow_fallback)

    def _retry_sleep(self, attempt: int, retry_after: Optional[str], cancel_event: Optional[threading.Event]) -> None:
        delay = RETRY_BASE_S * (2 ** attempt)
        if retry_after:
            try:
                delay = max(1.0, float(retry_after))
            except ValueError:
                pass
        delay = min(delay, RETRY_MAX_WAIT_S)
        if cancel_event is not None:
            if cancel_event.wait(delay):
                raise InterruptedError("Yêu cầu đã bị hủy trong lúc chờ thử lại.")
        else:
            time.sleep(delay)

    def _parse_tool_calls(self, raw_tool_calls: List[Dict[str, Any]]) -> List[ToolCall]:
        parsed: List[ToolCall] = []
        for idx, tc in enumerate(raw_tool_calls or []):
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "").strip()
            fn_args_raw = fn.get("arguments", "{}")
            parse_err: Optional[str] = None
            if isinstance(fn_args_raw, dict):
                fn_args = fn_args_raw
                raw_str = json.dumps(fn_args_raw, ensure_ascii=False)
            else:
                raw_str = str(fn_args_raw if fn_args_raw is not None else "{}")
                try:
                    loaded = json.loads(raw_str) if raw_str.strip() else {}
                    if isinstance(loaded, dict):
                        fn_args = loaded
                    else:
                        fn_args = {}
                        parse_err = f"arguments phải là JSON object, nhận {type(loaded).__name__}"
                except json.JSONDecodeError as exc:
                    fn_args = {}
                    parse_err = f"JSONDecodeError: {exc.msg}"
            parsed.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx + 1}"),
                    name=fn_name,
                    arguments=fn_args,
                    raw_arguments=raw_str,
                    parse_error=parse_err,
                )
            )
        return parsed

    def _finalize_response(
        self,
        content: str,
        reasoning: str,
        tool_calls: List[ToolCall],
        usage: Usage,
        latency: float,
        finish_reason: str,
        allow_fallback: bool,
    ) -> ChatResponse:
        fallback_used = False
        if not tool_calls and allow_fallback and "<function=" in content:
            fb = parse_fallback_xml_tool_calls(content)
            if fb:
                tool_calls = fb
                content = strip_tool_call_markup(content)
                fallback_used = True
        elif not allow_fallback and ("<tool_call>" in content or "</tool_call>" in content):
            content = strip_tool_call_markup(content)

        throughput = usage.completion_tokens / latency if latency > 0 else 0.0
        return ChatResponse(
            content=content,
            reasoning_content=reasoning,
            tool_calls=tool_calls,
            usage=usage,
            latency=latency,
            throughput=throughput,
            finish_reason=finish_reason,
            fallback_parsed=fallback_used,
        )

    def _sync_request(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        cancel_event: Optional[threading.Event],
        allow_fallback: bool,
    ) -> ChatResponse:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Yêu cầu đã bị hủy.")
            t0 = time.time()
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    t_total = time.time() - t0
                    body = json.loads(resp.read().decode("utf-8"))
                    choice_wrap = body["choices"][0]
                    choice = choice_wrap["message"]
                    finish_reason = choice_wrap.get("finish_reason") or ""
                    content = choice.get("content") or ""
                    reasoning = choice.get("reasoning") or choice.get("reasoning_content") or ""
                    parsed_tool_calls = self._parse_tool_calls(choice.get("tool_calls") or [])
                    usage_data = body.get("usage") or {}
                    usage = Usage(
                        prompt_tokens=int(usage_data.get("prompt_tokens") or 0),
                        completion_tokens=int(usage_data.get("completion_tokens") or 0),
                        total_tokens=int(usage_data.get("total_tokens") or 0),
                    )
                    return self._finalize_response(
                        content, reasoning, parsed_tool_calls, usage, t_total, finish_reason, allow_fallback
                    )
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(f"API Error {e.code}: {err_body[:500]}")
                if e.code in TRANSIENT_HTTP_CODES and attempt < self.max_retries:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    self._retry_sleep(attempt, retry_after, cancel_event)
                    continue
                raise last_err from e
            except (urllib.error.URLError, TimeoutError, ConnectionResetError) as e:
                last_err = RuntimeError(f"Connection Error ({type(e).__name__}): {e}")
                if attempt < self.max_retries:
                    self._retry_sleep(attempt, None, cancel_event)
                    continue
                raise last_err from e

        raise last_err or RuntimeError("Không gọi được máy chủ Qwen3.8.")

    def _stream_request(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for line in resp:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Luồng streaming đã bị hủy.")
                line_str = line.decode("utf-8", errors="replace").strip()
                if not line_str or line_str.startswith(":"):
                    continue
                if line_str == "data: [DONE]":
                    break
                if line_str.startswith("data: "):
                    try:
                        chunk = json.loads(line_str[6:])
                        if chunk.get("choices"):
                            delta = chunk["choices"][0].get("delta") or {}
                            if chunk.get("usage"):
                                delta = {**delta, "_usage": chunk["usage"]}
                            if chunk["choices"][0].get("finish_reason"):
                                delta = {**delta, "_finish_reason": chunk["choices"][0]["finish_reason"]}
                            yield delta
                        elif chunk.get("usage"):
                            yield {"_usage": chunk["usage"]}
                    except json.JSONDecodeError:
                        pass

    def _stream_collect(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        on_delta: Callable[[str], None],
        cancel_event: Optional[threading.Event],
        allow_fallback: bool,
    ) -> ChatResponse:
        t0 = time.time()
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        call_slots: Dict[int, Dict[str, Any]] = {}
        finish_reason = ""
        usage_data: Dict[str, Any] = {}

        for delta in self._stream_request(url, payload, headers, cancel_event):
            if "_usage" in delta:
                usage_data = delta["_usage"] or usage_data
            if "_finish_reason" in delta:
                finish_reason = delta["_finish_reason"] or finish_reason
            piece = delta.get("content")
            if piece:
                content_parts.append(piece)
                on_delta(piece)
            thought = delta.get("reasoning") or delta.get("reasoning_content")
            if thought:
                reasoning_parts.append(thought)
            for item in delta.get("tool_calls") or []:
                idx = int(item.get("index") or 0)
                slot = call_slots.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if item.get("id"):
                    slot["id"] = item["id"]
                fn = item.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

        t_total = time.time() - t0
        raw_calls = [call_slots[i] for i in sorted(call_slots)]
        usage = Usage(
            prompt_tokens=int(usage_data.get("prompt_tokens") or 0),
            completion_tokens=int(usage_data.get("completion_tokens") or 0),
            total_tokens=int(usage_data.get("total_tokens") or 0),
        )
        return self._finalize_response(
            "".join(content_parts),
            "".join(reasoning_parts),
            self._parse_tool_calls(raw_calls),
            usage,
            t_total,
            finish_reason,
            allow_fallback,
        )
