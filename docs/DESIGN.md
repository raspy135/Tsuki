# Tsuki (月) — Standalone Overnight RL & Overlay Trainer Design Report

> **One-liner:** *Put your idle GPU to work while you sleep.* **Tsuki** is a standalone, engine-agnostic overnight RLVR (GRPO) trainer that collects fast rollouts from your local inference server, verifies them deterministically, trains a lightweight weight **overlay** (BF16 dense+router delta or PEFT/GGUF LoRA), gates it against held-out regressions, and promotes it atomically before morning — with zero-risk rollback.

---

## 1. Motivation & Product Positioning

Most local LLM users run an inference server all day (`SmallTide`, `vLLM`, `SGLang`, `llama-server`, `Ollama`) and leave a powerful GPU sitting **100% idle for 7–9 hours every night**. Meanwhile:

- Existing RL frameworks (`verl`, `OpenRLHF`, `prime-rl`) target multi-node clusters and tightly couple vLLM + standard HF models.
- Existing "sleep-time" repos (`sleep-based-learning`, `sleepy-lm`) focus on toy SFT chat-memory prototypes rather than verifiable RLVR with regression gating.
- Custom-quantized / novel MoE models like **Inkling-2-Mini** (looped MoE + native NVFP4/MXFP8 experts) aren't supported by off-the-shelf RL pipelines, even though we already proved with `Inkling-2-Mini-Unbound-noloop` that targeted BF16 dense/controller LoRA edits deliver huge behavioral improvements without touching the frozen quantized experts.

**Tsuki** fills this exact gap as a **standalone, MIT-licensed tool** with two first-class targets from Day 1:
1. **Flagship Setup:** `SmallTide` + `Inkling-2-Mini` (BF16 dense + loop-controller overlay, `~25 MB` per night, zero inference slowdown).
2. **Universal Setup:** Any OpenAI-compatible server (`vLLM`, `SGLang`, `llama.cpp`, `Ollama`) + any Hugging Face model (standard PEFT LoRA / GGUF LoRA).

---

## 2. High-Level Architecture

Tsuki cleanly decouples **Rollout Generation**, **Deterministic Verification**, **Overlay Training**, and **Regression Gating** behind minimal interfaces:

```mermaid
flowchart LR
    T["Task Pool / Proxy Logs"] --> R["Rollout Engine (OpenAI API)"]
    R -->|"G=8 rollouts/prompt"| V["RLVR Verifiers (Code / Tool / Anti-Loop)"]
    V -->|"Filtered Advantage Groups"| TR["GRPO Trainer (PyTorch BF16/FP8)"]
    TR -->|"Candidate Overlay (~25-80 MB)"| G["Eval Gate (Held-Out + KL + Loop)"]
    G -->|"PASS: Atomic Promote"| O["overlays/current -> Restart Engine"]
    G -->|"FAIL: Keep Previous"| K["Morning Report + Zero Regression"]
```

### Core Interfaces (4 Pluggable Layers)

| Layer | Protocol | v0.1 Implementations |
|---|---|---|
| **`RolloutEngine`** | `start()`, `stop()`, `health()`, `generate_batch(prompts, G)` | `openai` (works with SmallTide, vLLM, SGLang, llama-server, Ollama, Strata) |
| **`RewardVerifier`** | `score(task, completion) -> RewardResult(score, pass, metrics)` | `code_sandbox` (Python/Rust tests), `tool_schema` (XML/JSON tool calls), `anti_loop` (verbatim + spiral penalty), `custom_python` |
| **`TrainerBackend`** | `train_grpo(groups, base_cfg, prev_overlay) -> OverlayArtifact` | `inkling2_overlay` (BF16 dense + loop controllers, FP8 frozen experts), `hf_peft` (Transformers + PEFT / Unsloth LoRA) |
| **`OverlayExporter`** | `export(artifact) -> target_format` | `smalltide_bf16_lora` (`.safetensors`), `hf_peft` (`adapter_model.safetensors`), `gguf_lora` (`adapter.gguf` via `convert_lora_to_gguf.py`) |

---

## 3. Multi-Engine Compatibility Matrix

| Inference Engine | Rollout Support | Nightly Overlay Format | How Engine Loads `overlays/current` |
|---|---|---|---|
| **SmallTide (Inkling-2)** | Native OpenAI API (`c=8..16`, `440–528 tok/s`) | Compact BF16 LoRA `.safetensors` (`~25 MB`) | `SMALLTIDE_OVERLAY=overlays/current/overlay.safetensors` (in-memory merge at startup in ~50 ms; zero 20 GB copy) |
| **vLLM** | Native OpenAI API | Standard HF PEFT LoRA | `--enable-lora --lora-modules tsuki=overlays/current` *(supports live hot-reload)* |
| **SGLang** | Native OpenAI API | Standard HF PEFT LoRA | `--enable-lora --lora-paths tsuki=overlays/current` |
| **llama.cpp (`llama-server`)** | Native OpenAI API | GGUF LoRA (`adapter.gguf`) | `--lora overlays/current/adapter.gguf` |
| **Ollama** | Native OpenAI API | HF PEFT or GGUF LoRA | `Modelfile` with `ADAPTER overlays/current` |

---

## 4. Nightly Sleep-Cycle Timeline (RTX PRO 6000 96 GB Reference)

```mermaid
flowchart TD
    S0["00:30 Wake: Snapshot active overlay & select N=120 RLVR tasks"]
    S1["00:32 Rollouts: SmallTide c=8 generates G=8 x 120 = 960 trajectories (~25-40 min)"]
    S2["01:10 Verify: Sandboxed code tests + tool schema + anti-loop scorer (~3 min)"]
    S3["01:15 Pause SmallTide: Free GPU VRAM cleanly"]
    S4["01:16 Train: Clipped GRPO / Dr. GRPO on variance-bearing groups (~30-45 min)"]
    S5["02:00 Export: Write versioned overlays/YYYY-MM-DD/overlay.safetensors (~25 MB)"]
    S6["02:02 Gate: Restart SmallTide with candidate overlay, run held-out suite (~15 min)"]
    S7["02:18 Promote or Rollback: Atomic pointer update + write reports/YYYY-MM-DD.md"]
    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
```

### Hardware & VRAM Budget
- **RTX PRO 6000 (96 GB — Flagship Inkling-2-Mini):**
  - Rollout phase: SmallTide `c=8` (`~28 GiB` VRAM, `440+ tok/s` aggregate).
  - Training phase: `lm.py` FP8-E4M3FN frozen experts (`~23 GiB`) + FP32 dense weights (`~4.3 GiB`) + LoRA & AdamW (`~0.6 GiB`) + gradient-checkpointed activations (`~12–20 GiB` @ `4096` ctx) = **`~40–48 GiB` peak VRAM** (tons of headroom!).
- **24 GB Consumer GPU (RTX 3090 / 4090 — Generic 7B–14B HF Models):**
  - Rollout phase: vLLM / llama-server (`~8–14 GiB`).
  - Training phase: `hf_peft` 4-bit QLoRA / Unsloth (`~14–20 GiB`).

---

## 5. RL Algorithm & Off-Policy Safety Design

Because rollouts come from a fast quantized inference engine (`NVFP4`, `FP8`, `GGUF Q4_K_M`) while PyTorch computes gradients in `BF16/FP8`, naive on-policy REINFORCE can diverge. Tsuki handles this cleanly:

1. **Variance Filtering (Dynamic Sampling, DAPO-style):**
   - Drop prompt groups where all `G` completions passed (`std(r) == 0`) or all `G` failed (`std(r) == 0`) — zero wasted gradient steps.
2. **Group-Normalized Advantages (Dr. GRPO):**
   - \( A_i = r_i - \mathrm{mean}(r_{1..G}) \) (avoiding std-division blow-up on near-identical rewards and length bias on long completions).
3. **Trainer-Side Reference Pass + Clipped Surrogate:**
   - Before each micro-batch update, compute `old_logprobs` and `ref_logprobs` (LoRA disabled = base model) directly inside the trainer, then apply clipped PPO/GRPO ratio (`clip_eps = 0.2`, upper clip `0.28` per DAPO) + explicit **KL-to-base anchor (`beta = 0.04–0.10`)** so sequential nightly overlays never drift into gibberish or forget base capabilities.
4. **Sequential Overnight Consolidation (No Catastrophic Forgetting):**
   - **Recommended default:** Warm-start from the previous promoted overlay's `(A, B)` weights while anchoring KL against the **immutable base model** (keeping `||delta|| / ||W||` strictly bounded, e.g., `< 0.03`).
   - Optionally mix `20%` anchor/replay examples from the fixed healthy coding/tool-use buffer (exactly how `fit_v2.py` preserved GPQA Diamond `78.3%` while driving loops to `0/50`).

---

## 6. v0.1 Verifier Suite (Coding & Tool-Use RLVR)

Every task in `tasks/*.jsonl` carries a deterministic verifier spec — **zero human labeling required**:

1. **`code_sandbox` (Python & Rust):**
   - Extracts fenced code blocks (or file patches), runs them inside a timeout-enforced temp workspace (`subprocess` with `timeout=15s`, stripped env, no network, restricted working dir) against hidden unit tests (`pytest` / `rustc` / `cargo test`).
   - Graded reward: `0.0` (syntax/compile error) → `0.2` (compiles/imports) → `0.2 + 0.8 * (passed / total)` (unit tests).
2. **`tool_schema` (Agentic Tool-Use):**
   - Validates `<tool_call>` / OpenAI JSON tool calls against the task's JSON Schema: valid syntax, allowed tool name, all required parameters present, exact parameter types, plus optional mock tool-result multi-turn verification.
3. **`anti_loop` (Always-On Penalty Modifier):**
   - Ported directly from SmallTide's loop detector: applies `-0.5` penalty if any exact paragraph repetition or paraphrased thinking spiral is detected, guaranteeing RL never re-introduces looping to game length.

---

## 7. Automated Eval Gate & Overlay Store

> [!IMPORTANT]
> **Golden Rule:** Tsuki must **never** wake you up to a worse model. Promotion is strictly gated and atomic.

### Promotion Criteria (All Must Pass)
1. **Target benchmark improvement (or non-regression):** Held-out coding & tool-use pass rate `>= baseline - 0.5%` (and strictly `>` baseline to promote a new overlay).
2. **Anti-loop floor:** `0` loops on the held-out loop stress subset (matching `noloop` guarantees).
3. **Distribution health (KL / PPL guard):** Mean KL vs base model on a fixed general-knowledge anchor set stays `< 0.08` and perplexity delta stays `< +0.05`.

### Versioned Overlay Layout
```text
overlays/
├── current -> 2026-12-06_0218/        # Atomic pointer (junction/symlink or active.json)
├── 2026-12-05_0215/
│   ├── overlay.safetensors            # ~25 MB compact BF16 LoRA (or PEFT adapter dir)
│   ├── manifest.json                  # Base model hash, hyperparams, parent overlay, delta norms
│   ├── eval_metrics.json              # Full held-out gate scores vs previous current
│   └── report.md                      # Human-readable morning summary
└── 2026-12-06_0218/
    └── ...
```
Rolling back anytime is one command: `tsuki rollback` (flips `current` back and restarts the server in seconds).

---

## 8. Tiny Hook Needed in SmallTide (`SMALLTIDE_OVERLAY`)

To eliminate copying the 20 GB `model-00001-of-00001.safetensors` every night, we only need **~40 lines** in `smalltide-model-inkling2`:

- New env var: `SMALLTIDE_OVERLAY=path/to/overlay.safetensors` (or a directory containing `overlay.safetensors`).
- Format (already emitted by [merge_v2.py](file:///c:/Users/raspb/git/smalltide/experiments/loop_study/merge_v2.py#L95-L110)): pairs of BF16 tensors `{st_key}.lora_A` `[r, in]` and `{st_key}.lora_B` `[out, r]` (already pre-scaled by `alpha / rank`).
- At dense-weight load time (before optional FP8 conversion), SmallTide computes `W_f32 += B @ A` on CPU in ~50 ms and uploads the merged tensor to GPU — **0% runtime overhead, 100% compatible with both BF16 and FP8 dense modes and DFlash 2!**

*(Even before adding `SMALLTIDE_OVERLAY`, Tsuki v0.1 can also fall back to `merge_v2.py`'s hardlinked directory mode.)*

---

## 9. Proposed Repository Layout (`c:\Users\raspb\git\tsuki`)

```text
tsuki/
├── pyproject.toml                 # Installable package + `tsuki` CLI entrypoint
├── README.md                      # Quickstart for SmallTide, vLLM, SGLang, llama.cpp
├── configs/
│   ├── inkling2_smalltide.toml    # Flagship RTX PRO 6000 Inkling-2-Mini config
│   └── qwen_vllm_peft.toml        # Generic vLLM + HF PEFT LoRA config
├── tsuki/
│   ├── cli.py                     # `sleep`, `collect`, `train`, `eval`, `promote`, `rollback`, `status`
│   ├── config.py                  # Pydantic/dataclass TOML config
│   ├── rollout/
│   │   ├── openai_client.py       # Async batched rollout generator (asyncio + httpx)
│   │   └── server_ctrl.py         # Process lifecycle (start / stop / health check / GPU wait)
│   ├── verifiers/
│   │   ├── base.py                # Verifier registry & composite reward combiner
│   │   ├── code_sandbox.py        # Isolated Python & Rust unit-test execution
│   │   ├── tool_schema.py         # Tool-call JSON/XML schema validation
│   │   └── anti_loop.py           # Exact + fuzzy thinking-spiral loop penalty
│   ├── trainers/
│   │   ├── grpo_loss.py           # Dr. GRPO clipped surrogate + KL-to-ref core
│   │   ├── inkling2.py            # Inkling-2-Mini BF16 dense+controller trainer (FP8 frozen experts)
│   │   └── hf_peft.py             # Standard Hugging Face + PEFT LoRA trainer
│   ├── overlay/
│   │   ├── store.py               # Versioned overlays, atomic promote/rollback, manifest
│   │   └── exporters.py           # SmallTide overlay, PEFT dir, GGUF LoRA conversion
│   └── gate/
│       ├── evaluator.py           # Held-out coding/tool/loop/KL regression gate
│       └── reporter.py            # Generates clean morning `report.md`
└── tasks/
    ├── seed_coding_python.jsonl   # Initial verifiable Python coding tasks
    ├── seed_coding_rust.jsonl     # Initial verifiable Rust coding tasks
    ├── seed_tool_use.jsonl        # Initial verifiable XML/JSON tool-call tasks
    └── eval_gate.jsonl            # Fixed held-out regression suite
```

---

## 10. Phased Implementation Roadmap

| Phase | Scope | Deliverable & Verification |
|---|---|---|
| **Phase 0 (SmallTide Hook)** | Add `SMALLTIDE_OVERLAY` in-memory BF16 LoRA merge to `smalltide-model-inkling2` | Verify loading `noloop` adapter overlay directly on stock `Inkling-2-Mini` produces bit-identical output to merged checkpoint in `< 100 ms` |
| **Phase 1 (Tsuki Core + Verifiers)** | Scaffold `c:\Users\raspb\git\tsuki`, OpenAI batched rollout collector, `code_sandbox` + `tool_schema` + `anti_loop` verifiers, overlay store | Dry-run `tsuki collect` against live SmallTide (`c=8`) and verify reward variance filtering on seed tasks |
| **Phase 2 (Dual Trainers)** | Implement `grpo_loss.py` + `inkling2.py` (reusing `lm.py` FP8-expert loader) + `hf_peft.py` (PEFT + GGUF LoRA export) | Complete 1 full synthetic mini-night (`tsuki sleep --tasks 16 --steps 10`) end-to-end on RTX PRO 6000 |
| **Phase 3 (Eval Gate & Scheduling)** | Held-out regression gate, KL/PPL drift check, morning Markdown report, Windows Task Scheduler / cron generator (`tsuki schedule`) | First real unattended midnight run on Inkling-2-Mini with automated morning report |
| **Phase 4 (Daytime Proxy — v0.2)** | Optional lightweight OpenAI proxy (`tsuki proxy`) to capture real daytime retries/edits/errors for sleep-time consolidation | Opt-in personal continual improvement from real usage |
