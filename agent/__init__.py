"""
Qwen3.8-27B Local Agent Framework
Optimized for RTX 3090 + vLLM + KLAIM offline investigation & evidence verification.
"""

from .client import ChatResponse, Message, QwenClient, ToolCall, Usage
from .evidence import DocumentProvenance, EvidenceItem, EvidenceLedger, resolve_document_provenance
from .runner import PROMPT_VERSION, AgentRunner, RunTrace
from .tools import RISK_EXEC, RISK_READ, RISK_WRITE, Tool, ToolAuditEvent, ToolRegistry, tool

__all__ = [
    "QwenClient",
    "Message",
    "ChatResponse",
    "ToolCall",
    "Usage",
    "Tool",
    "tool",
    "ToolRegistry",
    "ToolAuditEvent",
    "RISK_READ",
    "RISK_WRITE",
    "RISK_EXEC",
    "AgentRunner",
    "RunTrace",
    "PROMPT_VERSION",
    "EvidenceItem",
    "EvidenceLedger",
    "DocumentProvenance",
    "resolve_document_provenance",
]
