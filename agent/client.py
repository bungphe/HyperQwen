import json
import time
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional, Generator, Union
from dataclasses import dataclass, field

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]
    raw_arguments: str

@dataclass
class Message:
    role: str
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"role": self.role}
        if self.content is not None:
            d["content"] = self.content
        if self.reasoning_content:
            d["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.raw_arguments if isinstance(tc.raw_arguments, str) else json.dumps(tc.arguments)
                    }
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

class QwenClient:
    def __init__(
        self,
        base_url: str = "http://localhost:18020/v1",
        api_key: str = "trolyao-qwen38-secret-key",
        model: str = "qwen3.8-27b",
        timeout: int = 120
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def chat(
        self,
        messages: List[Union[Dict[str, Any], Message]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        stream: bool = False,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        presence_penalty: Optional[float] = None,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        thinking_token_budget: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        extra_body: Optional[Dict[str, Any]] = None
    ) -> Union[ChatResponse, Generator[Dict[str, Any], None, None]]:
        """Send a chat completion request with Qwen3.8-safe reasoning & sampling defaults."""
        formatted_messages = []
        for msg in messages:
            if isinstance(msg, Message):
                formatted_messages.append(msg.to_dict())
            else:
                formatted_messages.append(msg)

        thinking_off = (enable_thinking is False) or (reasoning_effort == "none")

        if temperature is None:
            temperature = 0.0 if thinking_off else 0.6
        if presence_penalty is None:
            presence_penalty = 0.2 if thinking_off else 0.5
        if not thinking_off:
            if top_p is None:
                top_p = 0.95
            if top_k is None:
                top_k = 20

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": formatted_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "presence_penalty": presence_penalty,
        }
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        if response_format:
            payload["response_format"] = response_format

        chat_template_kwargs: Dict[str, Any] = {}
        if enable_thinking is not None:
            chat_template_kwargs["enable_thinking"] = enable_thinking
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
            if reasoning_effort != "none":
                chat_template_kwargs["reasoning_effort"] = reasoning_effort

        # Prevent thinking from exhausting max_tokens and leaving empty content
        if not thinking_off:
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

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        url = f"{self.base_url}/chat/completions"

        if stream:
            payload["stream"] = True
            return self._stream_request(url, payload, headers)
        else:
            return self._sync_request(url, payload, headers)

    def _sync_request(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> ChatResponse:
        t0 = time.time()
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers)

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                t_total = time.time() - t0
                body = json.loads(resp.read().decode("utf-8"))
                choice_wrap = body["choices"][0]
                choice = choice_wrap["message"]
                finish_reason = choice_wrap.get("finish_reason") or ""
                
                content = choice.get("content") or ""
                reasoning = choice.get("reasoning") or choice.get("reasoning_content") or ""
                
                raw_tool_calls = choice.get("tool_calls", [])
                parsed_tool_calls = []
                for tc in raw_tool_calls:
                    fn = tc.get("function", {})
                    fn_name = fn.get("name", "")
                    fn_args_raw = fn.get("arguments", "{}")
                    try:
                        fn_args = json.loads(fn_args_raw) if isinstance(fn_args_raw, str) else fn_args_raw
                    except Exception:
                        fn_args = {}
                    parsed_tool_calls.append(ToolCall(
                        id=tc.get("id", f"call_{len(parsed_tool_calls)}"),
                        name=fn_name,
                        arguments=fn_args,
                        raw_arguments=fn_args_raw if isinstance(fn_args_raw, str) else json.dumps(fn_args)
                    ))

                usage_data = body.get("usage", {})
                usage = Usage(
                    prompt_tokens=usage_data.get("prompt_tokens", 0),
                    completion_tokens=usage_data.get("completion_tokens", 0),
                    total_tokens=usage_data.get("total_tokens", 0)
                )

                throughput = usage.completion_tokens / t_total if t_total > 0 else 0.0

                return ChatResponse(
                    content=content,
                    reasoning_content=reasoning,
                    tool_calls=parsed_tool_calls,
                    usage=usage,
                    latency=t_total,
                    throughput=throughput,
                    finish_reason=finish_reason
                )
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8")
            raise RuntimeError(f"API Error {e.code}: {err_body}")

    def _stream_request(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> Generator[Dict[str, Any], None, None]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers)

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for line in resp:
                line_str = line.decode("utf-8").strip()
                if not line_str or line_str.startswith(":"):
                    continue
                if line_str == "data: [DONE]":
                    break
                if line_str.startswith("data: "):
                    try:
                        chunk = json.loads(line_str[6:])
                        delta = chunk["choices"][0].get("delta", {})
                        yield delta
                    except json.JSONDecodeError:
                        pass
