"""
Qwen3.8-27B Local Agent Framework
Optimized for RTX 3090 + vLLM + DFlash2
"""

from .client import QwenClient, Message, ChatResponse
from .tools import Tool, tool, ToolRegistry
from .runner import AgentRunner

__all__ = ["QwenClient", "Message", "ChatResponse", "Tool", "tool", "ToolRegistry", "AgentRunner"]
