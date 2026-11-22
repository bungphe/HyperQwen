import json
import time
from typing import List, Dict, Any, Optional, Callable
from .client import QwenClient, Message, ToolCall, ChatResponse
from .tools import Tool, ToolRegistry

DEFAULT_SYSTEM_PROMPT = (
    "Bạn là trợ lý AI chuyên gia về đọc hiểu, phân tích tài liệu và suy luận logic trên mô hình Qwen3.8-27B cục bộ.\n"
    "Nguyên tắc bắt buộc khi đọc và phân tích văn bản:\n"
    "1. Dẫn chứng trước, kết luận sau: dùng `inspect_doc_outline`, `search_local_docs`, `read_local_doc` (và với hợp đồng/bản chào BHSK dùng `bhsk_inspect_contract`, `bhsk_read_section`, `bhsk_analyze_contract`) để đọc ĐẦY ĐỦ các đoạn liên quan trước khi kết luận; không trả lời dựa trên đoạn trích bị cắt cụt.\n"
    "2. Đối chiếu chặt chẽ mọi cột/nhóm đối tượng, ghi chú phụ, ngoại lệ ('trừ khi', 'loại trừ', 'không áp dụng', 'với điều kiện') và giới hạn phụ (sub-limit).\n"
    "3. Mọi con số, ngày tháng, điều khoản phải bám sát tài liệu hoặc kết quả công cụ; tuyệt đối không tự suy diễn dữ liệu hay thuật ngữ không có trong nguồn (nếu thiếu ghi rõ 'KHÔNG_CÓ_TRONG_TÀI_LIỆU'). Nếu bản Anh–Việt mâu thuẫn hoặc có cờ nghi ngờ OCR (`MAU_THUAN_SONG_NGU`, `OCR_NGHI_NGO`), phải nêu CẢ HAI giá trị và gắn nhãn `[Cần kiểm tra xác nhận]`, không tự chọn một bên.\n"
    "4. Khi cần tính toán, tra cứu hoặc chạy mã, hãy gọi công cụ thích hợp và trình bày câu trả lời tiếng Việt mạch lạc, có trích dẫn `[Trang | Mục/Bảng/Dòng]` rõ ràng."
)

class AgentRunner:
    def __init__(
        self,
        client: Optional[QwenClient] = None,
        tools: Optional[List[Tool]] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = 8,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        presence_penalty: Optional[float] = None,
        max_tokens: int = 6144,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = "medium",
        thinking_token_budget: Optional[int] = None,
    ):
        self.client = client or QwenClient()
        self.registry = ToolRegistry(tools or [])
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.default_chat_kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "max_tokens": max_tokens,
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "thinking_token_budget": thinking_token_budget,
        }

    def run(
        self,
        user_input: str,
        conversation_history: Optional[List[Message]] = None,
        on_thought: Optional[Callable[[str], None]] = None,
        on_tool_call: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        on_tool_result: Optional[Callable[[str, str], None]] = None,
        **chat_overrides: Any
    ) -> ChatResponse:
        messages: List[Message] = []
        if self.system_prompt:
            messages.append(Message(role="system", content=self.system_prompt))
        
        if conversation_history:
            messages.extend(conversation_history)

        messages.append(Message(role="user", content=user_input))

        call_kwargs = {**self.default_chat_kwargs, **chat_overrides}

        iteration = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        t_start = time.time()

        while iteration < self.max_iterations:
            iteration += 1
            openai_tools = self.registry.to_openai_tools() or None

            response = self.client.chat(
                messages=messages,
                tools=openai_tools,
                tool_choice="auto" if openai_tools else None,
                **call_kwargs
            )

            total_prompt_tokens += response.usage.prompt_tokens
            total_completion_tokens += response.usage.completion_tokens

            if response.reasoning_content and on_thought:
                on_thought(response.reasoning_content)

            if not response.tool_calls:
                response.latency = time.time() - t_start
                response.usage.prompt_tokens = total_prompt_tokens
                response.usage.completion_tokens = total_completion_tokens
                response.usage.total_tokens = total_prompt_tokens + total_completion_tokens
                response.throughput = response.usage.completion_tokens / response.latency if response.latency > 0 else 0.0
                return response

            assistant_msg = Message(
                role="assistant",
                content=response.content or None,
                reasoning_content=response.reasoning_content or None,
                tool_calls=response.tool_calls
            )
            messages.append(assistant_msg)

            for tc in response.tool_calls:
                if on_tool_call:
                    on_tool_call(tc.name, tc.arguments)

                tool_output = self.registry.execute(tc.name, tc.arguments)

                if on_tool_result:
                    on_tool_result(tc.name, tool_output)

                tool_msg = Message(
                    role="tool",
                    tool_call_id=tc.id,
                    name=tc.name,
                    content=tool_output
                )
                messages.append(tool_msg)

        final_response = self.client.chat(messages=messages, **call_kwargs)
        total_prompt_tokens += final_response.usage.prompt_tokens
        total_completion_tokens += final_response.usage.completion_tokens
        final_response.latency = time.time() - t_start
        final_response.usage.prompt_tokens = total_prompt_tokens
        final_response.usage.completion_tokens = total_completion_tokens
        final_response.usage.total_tokens = total_prompt_tokens + total_completion_tokens
        final_response.throughput = final_response.usage.completion_tokens / final_response.latency if final_response.latency > 0 else 0.0
        return final_response
