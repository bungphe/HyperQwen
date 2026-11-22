---
name: qwen38-agent
description: >-
  Operations, benchmarking, tool-calling execution, and client integration skill for
  Qwen3.8-27B on NVIDIA RTX 3090 with vLLM and DFlash2. Use whenever starting, managing,
  or building agent applications with the local Qwen38 model.
---

# Qwen38 Local Agent & Operations Skill

This skill guides the operation, diagnostic testing, benchmark measurement, and Agent tool integration for **Qwen3.8-27B** deployed locally on RTX 3090.

---

## 1. Quick Diagnostics & Health Check

### Health Check Endpoint
```bash
curl -I http://localhost:18020/health
```
Expected: `HTTP/1.1 200 OK`

### Live GPU & Speculative Acceptance Check
```bash
docker compose logs --tail 25 single
```
Look for `SpecDecoding metrics: Mean acceptance length: > 3.5, Avg Draft acceptance rate: > 35%`.

---

## 2. Running Inference & Benchmarking

### Benchmark Script
Run the automated benchmark suite:
```bash
python test_inference.py
```

### Interactive CLI Agent
Start the multi-turn ReAct agent with tool execution:
```bash
python tools/qwen_agent_cli.py
```

---

## 3. Python Client Integration

```python
from agent.client import QwenClient
from agent.runner import AgentRunner
from agent.skills.builtins import BUILTIN_SKILLS

client = QwenClient(base_url="http://localhost:18020/v1", api_key="trolyao-qwen38-secret-key")
runner = AgentRunner(client=client, tools=BUILTIN_SKILLS)

# Run autonomous task
response = runner.run("Viết một đoạn code Python tính 15 số Fibonacci đầu tiên và in kết quả.")
print("Final Answer:", response.content)
```

---

## 4. Configuration & Troubleshooting

| Issue | Cause | Resolution |
|---|---|---|
| `torch_call_dispatcher("aten::empty") failed` | WSL2 paravirtualization conflict with CUDA VMM | Ensure `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` in `.env` |
| VRAM Out of Memory (OOM) | KV cache allocation too large for desktop VRAM | Set `KV_MEM=3000000000` (~2.79 GiB) and `DFLASH_MAX_LEN=24576` |
| High TTFT on first request | FlashInfer JIT compiling `topk.cu` | Normal behavior on first cold run; subsequent runs are cached |
