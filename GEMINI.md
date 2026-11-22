# GEMINI.md

Rules and context for Google Antigravity & AI assistants operating in the `qwen38-27b-rtx3090` repository.

## Core Rules
1. **Never run combined shell commands** (e.g. `cmd1 && cmd2` or `cmd1; cmd2`). Always run individual commands sequentially.
2. **Never rebuild Docker image unless patches/code changed**. Use `docker compose --profile single up -d` for service management.
3. **Preserve VRAM budget**: Ensure `KV_MEM=3000000000` and `DFLASH_MAX_LEN=24576` remain configured in `.env` to prevent VRAM collision with Windows desktop apps.
4. **Offline/On-Prem Boundary**: Keep all tool executions, inference requests, and model parameters strictly local to `http://localhost:18020/v1`.
5. **CUDA Graphs Optimization**: Never add `--enforce-eager` to `EXTRA_ARGS`. CUDA Graphs are mandatory for Speculative Decoding (DFlash2 / MTP) to maintain > 75-100 tok/s single-stream throughput.
