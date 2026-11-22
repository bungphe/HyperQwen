# AGENTS.md

This file provides guidance to AI coding agents and external services (Hermes Mini, KLAIM, ToolHub) when interacting with the **Qwen3.8-27B** local deployment on NVIDIA RTX 3090.

---

## 1. Local Deployment Overview

- **Model:** `Qwen3.8-27B-W4A16-AutoRound-fast` (W4A16 quantized + int4-GPTQ lm_head + MTP 40k draft head)
- **Speculative Drafter:** `Qwen3.8-27B-DFlash2-W4A16` (Block drafter, $k=7$ draft tokens per verify step)
- **Serving Engine:** vLLM v0.27.1 (Custom patched with DeltaNet, FlashAttention-2, Marlin INT8/INT4)
- **Endpoint:** `http://localhost:18020/v1` (OpenAI-compatible API)
- **API Key:** Configured via `VLLM_API_KEY` (Default: `trolyao-qwen38-secret-key`)
- **Max Model Context:** 24,576 tokens (`DFLASH_MAX_LEN=24576`)
- **KV Cache Budget:** ~2.79 GiB pool (`KV_MEM=3000000000`)
- **VRAM Total:** ~18.1 GiB (Fits completely in 24 GB GDDR6X)

---

## 2. API Contract & Invocation Patterns

### 2.1. Standard Chat Completions

```python
import urllib.request, json

payload = {
    "model": "qwen3.8-27b",
    "messages": [
        {"role": "system", "content": "You are an expert AI assistant."},
        {"role": "user", "content": "Analyze the following document..."}
    ],
    "max_tokens": 1024,
    "temperature": 0.2
}
```

### 2.2. Native Tool Calling (Function Calling)

Qwen3.8-27B natively supports OpenAI-standard `tools` and `tool_choice`:

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate_insurance_premium",
            "description": "Calculates official insurance premium given risk class and coverage limit",
            "parameters": {
                "type": "object",
                "properties": {
                    "risk_class": {"type": "string", "enum": ["A", "B", "C"]},
                    "coverage_limit": {"type": "number"}
                },
                "required": ["risk_class", "coverage_limit"]
            }
        }
    }
]
```

### 2.3. Handling Reasoning / Thinking Tokens (`<think>`)

- Qwen3.8 uses a thinking parser (`--reasoning-parser qwen3`).
- In API responses, thought process tokens are delivered in `choice["message"]["reasoning_content"]` (or streamed via `choice["delta"]["reasoning_content"]`).
- Final user-facing text is in `choice["message"]["content"]`.
- When integrating with deterministic pipelines, always isolate `reasoning_content` from `content`.

---

## 3. Integration Guidelines with External Systems

### 3.1. Hermes Mini Offline

- Set `default_model: qwen38-27b` in `d:\projects\Hermes Mini Offline\configs\models.yaml`.
- Use `tool_call_mode: native` and `strip_think: true`.

### 3.2. KLAIM Insurance Platform

- **Rule of Thumb:** Use Qwen3.8 for extraction, translation, table parsing, and recommendation generation.
- **Strict Boundary:** Official rating formulas, rounding, and claim approvals MUST be executed by KLAIM's C# Rule Engine, not directly by LLM generation.

---

## 4. Operation & Maintenance Commands

```bash
# Check service health
curl -I http://localhost:18020/health

# View live GPU logs & acceptance rate
docker compose logs -f single

# Run benchmark suite
python test_inference.py

# Run interactive CLI agent
python tools/qwen_agent_cli.py
```
