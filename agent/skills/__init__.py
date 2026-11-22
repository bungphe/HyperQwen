"""
Built-in skills for Qwen3.8-27B Local Agent
"""

from .builtins import (
    BUILTIN_SKILLS,
    execute_python,
    search_local_docs,
    inspect_doc_outline,
    read_local_doc,
    calculate_insurance_premium,
    analyze_claim_pii,
    bhsk_inspect_contract,
    bhsk_read_section,
    bhsk_analyze_contract,
)

__all__ = [
    "BUILTIN_SKILLS",
    "execute_python",
    "search_local_docs",
    "inspect_doc_outline",
    "read_local_doc",
    "calculate_insurance_premium",
    "analyze_claim_pii",
    "bhsk_inspect_contract",
    "bhsk_read_section",
    "bhsk_analyze_contract",
]
