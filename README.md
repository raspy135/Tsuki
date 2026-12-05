# Tsuki (月)

**Standalone overnight RLVR / GRPO trainer & waking-log proxy for local LLM engines.**

Tsuki captures high-signal daytime trajectories (retries, aborts, tool-call recoveries, loops, coding turns) through a zero-dependency OpenAI-compatible proxy, then runs verifiable overnight **Dr. GRPO** training to bake compact weight **overlays** (BF16 dense+router delta for SmallTide / Inkling-2-Mini, or standard PEFT / GGUF LoRA for vLLM, SGLang, llama.cpp, and Ollama) gated against held-out regressions.

See [docs/DESIGN.md](docs/DESIGN.md) for the full architecture and roadmap.

## Quick Start

### 1. Daytime Waking-Log Proxy (Zero Dependencies)

```powershell
# Hijack :8000 -> upstream SmallTide/vLLM/llama-server on :8001
.\tsuki-proxy.cmd
# Or explicitly:
python -m tsuki proxy --listen 0.0.0.0:8000 --upstream http://127.0.0.1:8001 --log-users ryan
```

- Set each client's API Key to `tsuki-<name>` (e.g. `tsuki-ryan`, `tsuki-opencode`) for isolated `data/waking_logs/<user>/YYYY-MM-DD.jsonl` folders.
- Live stats: `GET http://127.0.0.1:8000/tsuki/stats` or `python -m tsuki logs`.

### 2. RLVR Rollouts, Dr. GRPO Training & Eval Gate

```powershell
# Run held-out Eval Gate against live server:
python -m tsuki eval --config configs\inkling2_smalltide.toml

# Distill daytime waking logs into dream RLVR tasks:
python -m tsuki dream --config configs\inkling2_smalltide.toml --out data\dreams.jsonl

# Collect G=8 rollouts per task & score with sandboxed code/tool/anti-loop verifiers:
python -m tsuki collect --config configs\inkling2_smalltide.toml --out data\rollouts.jsonl

# Train Dr. GRPO overlay (use your PyTorch CUDA venv):
C:\Users\raspb\git\smalltide\experiments\loop_study\venv\Scripts\python.exe -m tsuki train --config configs\inkling2_smalltide.toml --rollouts data\rollouts.jsonl --out overlays\cand\overlay.safetensors

# Run the complete automated midnight cycle (collect -> train -> eval gate -> promote/rollback + morning report):
C:\Users\raspb\git\smalltide\experiments\loop_study\venv\Scripts\python.exe -m tsuki sleep --config configs\inkling2_smalltide.toml

# Manage versioned overlays:
python -m tsuki overlays
python -m tsuki rollback
```

For **vLLM / SGLang / llama.cpp / Ollama**, copy [configs/generic_peft.toml](configs/generic_peft.toml) (uses `backend = "hf_peft"` and exports standard PEFT LoRA + optional GGUF LoRA).
