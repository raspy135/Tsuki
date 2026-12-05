# Tsuki (月)

**Standalone overnight RLVR / GRPO trainer & waking-log proxy for local LLM engines.**

Tsuki captures high-signal daytime trajectories (retries, aborts, tool-call recoveries, loops, coding turns) through a zero-dependency OpenAI-compatible proxy, then runs verifiable overnight GRPO training to bake compact weight **overlays** (BF16 dense+router delta for SmallTide / Inkling-2-Mini, or standard PEFT / GGUF LoRA for vLLM, SGLang, llama.cpp, and Ollama) gated against held-out regressions.

See [docs/DESIGN.md](docs/DESIGN.md) for the full architecture and roadmap.

## Quick Start: Start Logging Daytime Conversations Now

Zero external Python dependencies required (`python >= 3.10` stdlib only):

```powershell
# Forward http://127.0.0.1:8001/v1 -> http://127.0.0.1:8000/v1 (SmallTide, vLLM, llama-server, etc.)
python -m tsuki proxy --listen 127.0.0.1:8001 --upstream http://127.0.0.1:8000
```

Then point your client (OpenCode, Cline, Open WebUI, Continue, etc.) to `http://127.0.0.1:8001/v1`.

- All logs stay **100% local** in `data/waking_logs/YYYY-MM-DD.jsonl` (gitignored).
- Check live capture stats anytime: `GET http://127.0.0.1:8001/tsuki/stats` or `python -m tsuki logs`.
- Non-chat routes (`/v1/models`, `/health`, `/expert-map`, `/v1/tide/*`) pass straight through transparently.
