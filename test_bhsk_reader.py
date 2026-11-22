#!/usr/bin/env python3
"""End-to-end verification suite for bhsk_contract_reader across real BHSK formats."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

from agent.bhsk import BhskOcrClient, BhskContractAnalyzer, preprocess_ocr_result
from agent.runner import AgentRunner
from agent.skills.builtins import BUILTIN_SKILLS

SCRATCH_MULTI = Path(
    r"C:\Users\tohan\.gemini\antigravity\brain\dbb9a970-3e06-42b2-b4ce-4bdc47c1596c\scratch\multi_ocr_probe"
)
HD25_ASSEMBLED = Path(
    r"C:\Users\tohan\.gemini\antigravity\brain\dbb9a970-3e06-42b2-b4ce-4bdc47c1596c\scratch\hd25_ocr\assembled.json"
)
HD25_PDF = Path(r"D:\ho_so_hop_dong_mau\ISR.VP.D09.ANC.26.HD25\ISR.VP.D09.ANC.26.HD25.pdf")
VP_PDF = Path(r"D:\ho_so_hop_dong_mau\ISR.VP.D09.ANC.26.HD25\VP.2025.31775_GE VERNOVA.pdf")
PL7_PDF = Path(r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK\Mau hop dong ITC\6068 PL7.pdf")
PL5_PDF = Path(r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK\Mau hop dong ITC\6068 PL5.pdf")
BO_MD = Path(
    r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK\Mau hop dong BO\Quotation_Benefits_One_SME_Facility_template_ da sưa loi chinh ta.md"
)
Z6028_MD = Path(r"d:\projects\klaim-agent-integration\docs\source\Tai lieu du an BHSK\Bo mau hop dong_Tung gui\6028\KH Z - Mẫu 6028.md")
SDBS_JSON = SCRATCH_MULTI / "sdbs_mau1_all.json"

OUT_DIR = Path(
    r"C:\Users\tohan\.gemini\antigravity\brain\dbb9a970-3e06-42b2-b4ce-4bdc47c1596c\scratch\bhsk_e2e"
)


def test_stage1_all_formats() -> None:
    print("=== 1. STAGE-1 POST-PROCESSING & AUDIT ACROSS 7 BHSK FORMATS ===")
    ocr_cli = BhskOcrClient()
    health = ocr_cli.health()
    assert health.get("status") == "healthy", f"ocr_pro not healthy: {health}"
    print(f"  [OK] ocr_pro healthy: version={health.get('release')} table_extract={health.get('table_extract')}")

    # 1) HD25 95-page scan JSON
    hd25_prep = preprocess_ocr_result(json.loads(HD25_ASSEMBLED.read_text(encoding="utf-8")), HD25_PDF.name)
    assert hd25_prep["classification"]["family_code"] == "HD-2"
    assert hd25_prep["classification"]["rule_base"] == "9996"
    assert hd25_prep["stats"]["token_saving_pct"] >= 60.0
    warn_types = {w["type"] for w in hd25_prep["warnings"]}
    assert "MAU_THUAN_SONG_NGU" in warn_types
    assert "MERGED_CELL_CROSS_PAGE" in warn_types
    assert "OCR_NGHI_NGO" in warn_types
    assert any("roster_stats" in t for t in hd25_prep["tables_summary"]), "Missing Python roster stats on PART VIII"
    print(f"  [OK] HD25 (95p scan, HD-2): saving={hd25_prep['stats']['token_saving_pct']}%, warnings={len(hd25_prep['warnings'])}")

    # 2) Live batched/single PDF upload check on HD25 P1-2
    raw_hd25_p12, meta_p12 = ocr_cli.load_or_ocr(HD25_PDF, pages="1-2", dpi=180, cache_dir=OUT_DIR / "_cache")
    assert len(raw_hd25_p12.get("pages", [])) == 2
    print(f"  [OK] Live ocr_pro HD25 p1-2: mode={meta_p12['ingest_mode']}")

    # 3) VP.2025.31775 quotation (live ocr_pro p1-6)
    raw_vp, _ = ocr_cli.load_or_ocr(VP_PDF, pages="1-6", cache_dir=OUT_DIR / "_cache")
    vp_prep = preprocess_ocr_result(raw_vp, VP_PDF.name)
    assert vp_prep["classification"]["doc_kind"] == "QUOTATION"
    assert any(w["type"] == "MAU_THUAN_SONG_NGU" and "30000000" in str(w["detail"]) for w in vp_prep["warnings"])
    print(f"  [OK] VP.2025.31775 (Quotation p1-6): warnings={len(vp_prep['warnings'])}")

    # 4) 6068 PL7 InterCare Group (live ocr_pro p1-3,15-17)
    raw_pl7, _ = ocr_cli.load_or_ocr(PL7_PDF, pages="1-3,15-17", cache_dir=OUT_DIR / "_cache")
    pl7_prep = preprocess_ocr_result(raw_pl7, PL7_PDF.name)
    assert pl7_prep["classification"]["family_code"] == "HD-3"
    assert pl7_prep["stats"]["token_saving_pct"] >= 45.0
    assert any(w["type"] == "HEADER_SPLIT_REPAIRED" for w in pl7_prep["warnings"])
    print(f"  [OK] 6068 PL7 (HD-3 Group ITC): saving={pl7_prep['stats']['token_saving_pct']}%")

    # 5) 6068 PL5 InterCare Individual full 9p (live ocr_pro)
    raw_pl5, _ = ocr_cli.load_or_ocr(PL5_PDF, cache_dir=OUT_DIR / "_cache")
    pl5_prep = preprocess_ocr_result(raw_pl5, PL5_PDF.name)
    assert pl5_prep["classification"]["family_code"] == "HD-4"
    assert pl5_prep["classification"]["doc_kind"] == "CONTRACT_INDIVIDUAL_ARTICLES"
    assert pl5_prep["rescued_tables_count"] >= 1
    assert not any(w["type"] == "MAU_THUAN_SONG_NGU" for w in pl5_prep["warnings"]), "False dual-limit bilingual conflict!"
    print(f"  [OK] 6068 PL5 (HD-4 Individual 9p): rescued={pl5_prep['rescued_tables_count']}, warnings={len(pl5_prep['warnings'])}")

    # 6) SDBS + Benefits One + 6028 classification checks
    sdbs_prep = preprocess_ocr_result(json.loads(SDBS_JSON.read_text(encoding="utf-8")), "1.1 Mẫu SĐBS.pdf")
    assert sdbs_prep["classification"]["doc_kind"] == "ENDORSEMENT"
    raw_bo, _ = ocr_cli.load_or_ocr(BO_MD)
    bo_prep = preprocess_ocr_result(raw_bo, BO_MD.name)
    assert bo_prep["classification"]["family_code"] == "HD-5"
    raw_6028, _ = ocr_cli.load_or_ocr(Z6028_MD)
    z6028_prep = preprocess_ocr_result(raw_6028, Z6028_MD.name)
    assert z6028_prep["classification"]["family_code"] == "HD-1"
    print("  [OK] SDBS + BO (HD-5) + 6028 (HD-1) classified 100%")


def test_e2e_qwen38_contracts() -> None:
    print("\n=== 2. END-TO-END BHSK_CONTRACT_READER WITH LOCAL QWEN3.8 ===")
    analyzer = BhskContractAnalyzer(cache_dir=OUT_DIR / "_cache")
    targets = [
        ("VP_2025_31775", VP_PDF, "1-6"),
        ("6068_PL7", PL7_PDF, "1-3,15-17"),
        ("6068_PL5_full9p", PL5_PDF, None),
        ("HD25_full95p_cached_ocr", HD25_ASSEMBLED, None),
    ]
    for label, path, pages in targets:
        t0 = time.perf_counter()
        res = analyzer.analyze(path, pages=pages, run_llm=True, output_dir=OUT_DIR / label)
        dt = time.perf_counter() - t0
        p1 = res["pass1_general_and_rules"]
        p2 = res["pass2_benefits_and_financials"]
        p3 = res["pass3_risk_synthesis"]
        md = res["markdown_report"]
        assert p1 and isinstance(p1, dict), f"Empty pass1 for {label}"
        assert p2 and isinstance(p2, dict), f"Empty pass2 for {label}"
        assert p3 and isinstance(p3, dict), f"Empty pass3 for {label}"
        assert "## 1. Danh sách Cần người kiểm tra xác nhận" in md
        assert Path(res["saved_files"]["json"]).is_file()
        assert Path(res["saved_files"]["markdown"]).is_file()
        print(
            f"  [OK] {label}: {dt:.1f}s | tok={res['llm_tokens_used']} | "
            f"cls={res['classification']['family_code']}/{res['classification']['doc_kind']} | "
            f"warnings={len(res['stage1_warnings'])} | md_chars={len(md)}"
        )
        if label in ("VP_2025_31775", "HD25_full95p_cached_ocr"):
            # Verify bilingual conflict (30M vs 36M) appears cleanly in extracted output
            blob = json.dumps(res, ensure_ascii=False)
            assert "36000000" in blob or "36,000,000" in blob
            assert "30000000" in blob or "30.000.000" in blob
            print(f"       -> Confirmed 30M vs 36M bilingual discrepancy preserved in {label} JSON & report")


def test_agent_react_tool_calling() -> None:
    print("\n=== 3. AGENT RUNNER REACT TOOL CALLING WITH BHSK TOOLS ===")
    runner = AgentRunner(tools=BUILTIN_SKILLS, max_iterations=6)
    called_tools = []

    def on_tool(name, args):
        called_tools.append(name)
        print(f"  [Tool] {name}({args})")

    prompt = (
        f"Hãy dùng công cụ BHSK (`bhsk_inspect_contract` và `bhsk_read_section`) để kiểm tra tệp hợp đồng `{PL5_PDF}`: "
        "(1) Cho biết hợp đồng thuộc loại nào và có những cảnh báo OCR nghi ngờ nào; "
        "(2) Đọc phần quyền lợi bổ sung Ngoại trú (mức tổng/năm của gói Diamond và Essential)."
    )
    resp = runner.run(prompt, on_tool_call=on_tool)
    print(f"  Agent tools called: {called_tools} | tokens={resp.usage.total_tokens} | dt={resp.latency:.1f}s")
    print(f"  Answer snippet:\n{resp.content[:700]}")
    assert any(t.startswith("bhsk_") for t in called_tools), f"Expected bhsk_* tool call, got {called_tools}"
    assert "Diamond" in resp.content and ("63.000.000" in resp.content or "63,000,000" in resp.content or "168" in resp.content)


if __name__ == "__main__":
    test_stage1_all_formats()
    test_e2e_qwen38_contracts()
    test_agent_react_tool_calling()
    print("\nALL BHSK READER TESTS PASSED 100%")
