"""Built-in skills for Qwen3.8-27B Offline Agent."""

from .builtins import (
    BUILTIN_SKILLS,
    DEV_ONLY_SKILLS,
    PRODUCTION_SKILLS,
    analyze_claim_pii,
    bhsk_analyze_contract,
    bhsk_inspect_contract,
    bhsk_read_section,
    calculate_insurance_premium,
    create_workspace_skills,
    execute_python,
    inspect_doc_outline,
    read_local_doc,
    search_local_docs,
)
from .document_tools import build_document_tools
from .excel_tools import build_excel_tools

__all__ = [
    "BUILTIN_SKILLS",
    "PRODUCTION_SKILLS",
    "DEV_ONLY_SKILLS",
    "create_workspace_skills",
    "build_document_tools",
    "build_excel_tools",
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
