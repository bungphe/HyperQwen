"""Kiểm thử hồi quy giao thức kiểm định câu bảng OCR và bộ kiểm tra response_format trong Qwen3.8.

Chạy offline (không cần GPU):
    pytest bench/test_ocr_table_citation_protocol.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "bench") not in sys.path:
    sys.path.insert(0, str(REPO / "bench"))

from agent.client import QwenClient
import ocr_table_citation_benchmark as bench
from ocr_table_citation_benchmark import validate_response_format


def test_validate_response_format_blocks_empty_enum_nested() -> None:
    """Chặn sớm `enum: []` (gây HTTP 500 trên vLLM 0.32 / xgrammar) trước khi gọi server."""
    bad = {
        "type": "json_schema",
        "json_schema": {
            "name": "empty_enum_select",
            "strict": True,
            "schema": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {"key": {"type": "string", "enum": []}},
                        "required": ["key"],
                        "additionalProperties": False,
                    },
                    {"type": "object", "properties": {}, "additionalProperties": False},
                ]
            },
        },
    }
    with pytest.raises(ValueError, match="empty enum"):
        validate_response_format(bad)

    # Read-only parity check on agent.client.QwenClient._build_payload (not on .NET DA1 path)
    client = QwenClient(base_url="http://127.0.0.1:18021/v1", api_key="dummy-test-key")
    payload = client._build_payload(
        messages=[{"role": "user", "content": "test"}],
        tools=None,
        tool_choice="none",
        temperature=0,
        enable_thinking=False,
        response_format=bench.STEP4_SINGLE_VERIFY_SCHEMA,
    )
    assert payload["temperature"] == 0
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert "tools" not in payload
    assert payload["response_format"] == bench.STEP4_SINGLE_VERIFY_SCHEMA


def test_validate_response_format_accepts_all_klaim_compatible_schemas() -> None:
    schemas = [
        {"type": "json_object"},
        bench.build_step2_review_schema(1, 0, 2),
        bench.build_step2_review_schema(0, 0, 0),
        bench.build_step3_select_schema(["L1", "L2"]),
        bench.build_step3_select_schema([]),  # empty options -> refusal-only {} schema, no enum=[]
        bench.STEP4_SINGLE_VERIFY_SCHEMA,
        bench.DIAGNOSTIC_V2_SCHEMA,
    ]
    client = QwenClient(base_url="http://127.0.0.1:18021/v1", api_key="dummy-test-key")
    for rf in schemas:
        validate_response_format(rf)
        payload = client._build_payload(
            messages=[{"role": "user", "content": "test"}],
            tools=[{"type": "function", "function": {"name": "dummy", "parameters": {"type": "object"}}}],
            tool_choice="none",
            temperature=0,
            enable_thinking=False,
            response_format=rf,
        )
        assert "tools" not in payload
        assert "tool_choice" not in payload
        assert payload["temperature"] == 0
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert "reasoning_effort" not in payload
        assert payload["response_format"] == rf


def test_step2_parser_reproduces_and_classifies_invalid_review_causes() -> None:
    # 1. Echoed draft objects inside scope (reproduced in R03 free mode -> F96C2 invalid-review)
    echoed = json.dumps({
        "same": [],
        "different": [],
        "scope": [{"point": "Hoan 100%", "quotes": {"R2": "Du kien hoan 100%"}}],
        "missing": True,
        "action": True,
    })
    r_echo = bench.parse_step2_review(echoed, scope_len=1)
    assert not r_echo["valid"] and r_echo["error"] == "invalid-index"

    # 2. Out-of-range 1-based index
    r_oob = bench.parse_step2_review('{"same":[],"different":[],"scope":[1],"missing":true,"action":true}', scope_len=1)
    assert not r_oob["valid"] and r_oob["error"] == "invalid-index"

    # 3. Missing scope field
    r_miss = bench.parse_step2_review('{"same":[0],"different":[],"missing":true,"action":true}', scope_len=1)
    assert not r_miss["valid"] and r_miss["error"] == "missing-scope"

    # 4. Wrong type for scope
    r_type = bench.parse_step2_review('{"same":[],"different":[],"scope":false,"missing":true,"action":true}', scope_len=1)
    assert not r_type["valid"] and r_type["error"] == "scope-wrong-type"

    # 5. Valid explicit empty rejection and valid 0-based approval
    r_empty = bench.parse_step2_review('{"same":[0],"different":[],"scope":[],"missing":true,"action":true}', scope_len=2)
    assert r_empty["valid"] and r_empty["scope"] == []
    r_ok = bench.parse_step2_review('{"same":[],"different":[],"scope":[0],"missing":true,"action":true}', scope_len=2)
    assert r_ok["valid"] and r_ok["scope"] == [0]


def test_step3_and_step4_parsers_enforce_strict_running_protocol() -> None:
    # Step 3: only {"key": <in options>} or {}
    assert bench.parse_step3_select("{}", {"L1", "L2"})["abstained"] is True
    assert bench.parse_step3_select('{"key":"L2"}', {"L1", "L2"})["valid"] is True
    assert bench.parse_step3_select('{"key":"L99"}', {"L1", "L2"})["error"] == "invalid-key"
    assert bench.parse_step3_select('{"key":"L1","reason":"extra"}', {"L1", "L2"})["error"] == "invalid-schema"

    # Step 4: only single field {"decision": <enum of 6>}, no extra keys
    for dec in bench.VALID_DECISIONS:
        r = bench.parse_step4_single(json.dumps({"decision": dec}))
        assert r["valid"] and r["decision"] == dec
    assert bench.parse_step4_single('{"decision":"supported","reason":"extra"}')["error"] == "invalid-schema"
    assert bench.parse_step4_single('{"decision":"approved"}')["error"] == "invalid-decision"
    assert bench.parse_step4_single("Không đủ căn cứ")["error"] == "invalid-json"


def test_labeled_dataset_coverage_holdout_and_zero_raw_leak() -> None:
    cases = bench.build_labeled_cases()
    core = [c for c in cases if c.split == "core"]
    holdout = [c for c in cases if c.split == "holdout"]
    assert len(core) == 16
    assert len(holdout) == 8

    dims = " ".join(c.dimension for c in cases)
    for required_dim in (
        "pos=first",
        "pos=middle",
        "pos=last",
        "len=1200",
        "cols=3",
        "cols=4",
        "cols=5",
        "cols=6",
        "lang=vi",
        "lang=en",
        "lang=bilingual",
        "header=unknown",
        "cond_after=dropped",
        "exc_other_col",
        "two_groups",
        "truncated",
        "quotation_table",
        "prompt_injection",
        "fake_pii",
    ):
        assert required_dim in dims, f"Missing required benchmark dimension: {required_dim}"

    # Verify strip_raw guarantees no raw content leaks to persisted logs/JSON
    sanitized = bench.strip_raw({"http": 200, "req_sha": "abc", "resp_sha": "def", "_content": "SENSITIVE"})
    assert "_content" not in sanitized
    assert "SENSITIVE" not in json.dumps(sanitized)


def test_df719_1a167_controlled_replay_schemas_parsers_and_pairs() -> None:
    import df719_1a167_controlled_replay as replay

    # Validate dual Step 3 schemas (including empty options -> no enum=[])
    validate_response_format(replay.build_step3_key_point_schema(["L1", "L2"]))
    validate_response_format(replay.build_step3_key_point_schema([]))

    # Parser checks for key+point mode (CitationRepair.Select wire format)
    assert replay.parse_step3_key_point("{}", {"L1"})["abstained"] is True
    assert replay.parse_step3_key_point('{"key":"L1","point":"Điều khoản nêu phạm vi hoàn phí theo ngày còn lại."}', {"L1"})["valid"] is True
    assert replay.parse_step3_key_point('{"key":"L99","point":"Điều khoản nêu phạm vi hoàn phí theo ngày còn lại."}', {"L1"})["error"] == "invalid-key"
    assert replay.parse_step3_key_point('{"key":"L1","point":"Quá ngắn"}', {"L1"})["error"] == "invalid-point"
    assert replay.parse_step3_key_point('{"key":"L1","point":"Có dấu ba chấm..."}', {"L1"})["error"] == "invalid-point"

    # Controlled-pair structure checks: DF719 has filled + empty-edge + adjacent-empty + swapped-col + 2 negative controls
    cases = replay.build_controlled_single_cases()
    df_ids = {c["case_id"] for c in cases if c["group"] == "DF719"}
    a167_ids = {c["case_id"] for c in cases if c["group"] == "1A167"}
    holdout_ids = {c["case_id"] for c in cases if c["split"] == "holdout"}
    assert len(df_ids) == 6
    assert len(a167_ids) == 5
    assert len(holdout_ids) == 6
    # Verify DF_A1..DF_A4 keep the EXACT same claim.point and differ ONLY in table cell layout / empty cells
    df_points = {c["claim"]["point"] for c in cases if c["case_id"] in {"DF_A1_filled_control", "DF_A2_empty_both_edges", "DF_A3_adjacent_empty_right", "DF_A4_empty_left_swapped_col"}}
    assert len(df_points) == 1

    # Verify all 4 invalid-review subtypes and Step 1 draft parser
    inv_cases = replay.build_invalid_review_4_subtypes()
    assert len(inv_cases) == 4
    assert {c["subtype"] for c in inv_cases} == {
        "wrong_type_or_echoed_objects",
        "missing_scope_field_check",
        "out_of_range_index_check",
        "truncated_json_length_limit",
    }
    assert replay.parse_step1_draft('{"same":[],"different":[],"scope":[{"point":"x","quotes":{"R1":"y"}}],"missing":"","action":""}')["valid"] is True
    assert replay.parse_step1_draft('{"same":[],"different":[]}')["valid"] is False

