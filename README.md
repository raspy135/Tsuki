# Tsuki (月)


<p align="center">
  <img src="docs/banner.png" alt="SmallTide × Tsuki — Serves by day. Learns by night." width="720" />
</p>

<p align="center"><strong>Serves by day. Learns by night.</strong></p>

**Tsuki** is a pure-Rust + CUDA continual RL & self-distillation engine built to pair seamlessly with **[SmallTide](https://github.com/raspy135/SmallTide)**. It turns your daytime chats, tool runs, fixes, and user corrections into a compact `6–32 MB` BF16 weight overlay overnight — using **`+242–274 MiB` extra VRAM ($O(1)$ in dataset token count)**, **zero Python/PyTorch**, and **0% serving slowdown**.

> Benchmarked on **96 GB workstation GPUs (RTX PRO 6000)** and **128 GB unified-memory DGX Spark GB10** — with only `+242–274 MiB` extra dream VRAM, Qwen4-35B-A3B full 40-layer continual RL runs **inside the live SmallTide server, on the model that is already loaded** (`tsuki serve`). On SmallTide's 16 GB profile the server process went `14.12 GiB → 14.16 GiB` across a dream (see [Sharing the model with the server](#sharing-the-model-with-the-server-tsuki-serve)).

> **Memory correction (December 2026).** Earlier versions of this README said a dream costs only `+242–274 MiB` next to a running SmallTide server. That figure was the dream's own statistics. Until this release `tsuki dream` also loaded a **second copy of the model** in its own process (up to `21.6 GiB` with every expert resident), so it did not fit next to a server on small GPUs. This is fixed: when the server is started with `tsuki serve`, the dream runs inside it and borrows its weights, expert pool and pager. A buffer-size bug that could overwrite `64 KiB` of neighbouring VRAM during a dream was fixed at the same time.

---

## Why Tsuki + SmallTide?

| | PyTorch LoRA / GRPO | **SmallTide × Tsuki (Pure Rust)** |
| :--- | :--- | :--- |
| **Verified Hardware** | `48–80 GB+` (`41.61 GiB` peak on 30B; Qwen4-35B BF16 weights alone `~70 GB`) | **96 GB GPU & 128 GB DGX Spark** (dream shares the server's model: `+242–274 MiB`; SmallTide 16 GB profile measured at `14.2 GiB` total, ~4× slower than all-resident) |
| **Extra Training VRAM** | **`+12.84 GiB`** (`41.61 GiB` peak, measured 30B PyTorch LoRA GRPO w/ grad ckpt) | **`+242–274 MiB`** (Qwen4-35B-A3B on top of the model the server already holds, $O(1)$ in tokens; `+610 MiB` on 30B Inkling-2-Mini) |
| **Compute Scaling** | $O(T^2)$ attention backprop × multi-epoch | **$O(1)$ per-token Method-B VJP · 1-pass closed-form** |
| **Runtime Stack** | Python + PyTorch + CUDA venv | **Single native Rust binary (zero Python)** |
| **Serving Overhead** | Runtime LoRA adapter matmul cost | **`0%` (direct BF16/FP8 merge at startup)** |
| **Long-Term Overlay Size** | Grows per adapter / checkpoint | **`≤ 32 MB` default** (configurable via `--max-stacked-rank`, e.g. `64` / `128` / `256` / `0`=uncapped + 14-gen rollback) |

---

## Sharing the Model with the Server (`tsuki serve`)

`tsuki serve <env file>` is the SmallTide server (same `.env` presets, same endpoints) plus one extra endpoint that lets `tsuki dream` run **inside the server process**. The dream then uses the dense weights, the expert pool and the TideLM pager the server already has, so no second copy of the model is loaded and cold experts are streamed from RAM/NVMe by SmallTide itself.

| | All experts in VRAM (96 GB profile) | SmallTide 16 GB profile (`10.16 GiB` experts in VRAM, `6 GiB` in RAM, rest on NVMe) |
| :--- | :--- | :--- |
| Second copy of the model | none | none |
| Extra VRAM during the dream | `+272 MiB` | `+272–274 MiB` |
| Server process VRAM, before → after | `23.30 → 23.40 GiB` | `14.12 → 14.16 GiB` |
| Dream time (54 sequences, 44K response tokens) | `365 s` | `1446–1933 s` |
| Result (`tau` / live gain / live KL) | `1.25` / `+0.0201` / `0.0023` | `1.25` / `+0.0196` / `0.0022` |
| Night 2 stacked on Night 1, then `0.9 s` hot reload | — | verified |

- Measured on an RTX PRO 6000 with the server limited by SmallTide's published 16 GB profile; it has not yet been run on a physical 16 GB card.
- On the 16 GB profile a dream is about **4–5× slower** than with every expert in VRAM: a dream is a prefill-style workload, each 256-token chunk routes to most experts of a layer, and the ones outside VRAM are fetched (exactly, none skipped) for every chunk.
- While a dream runs, the server holds chat requests and answers them when the dream ends.
- **Standalone mode** (`tsuki dream --server none`, or a server that was not started with `tsuki serve`): the dream loads its own copy of the model (BF16 dense `4.34 GiB` + experts, `14.8 GiB` with the 16 GB profile's expert budget via `--expert-vram-mb 10400 --expert-ram-mb 6144`, up to `21.6 GiB` with every expert resident). On a GPU that cannot hold both, stop the server first.

---

## Benchmarks

### 1. Qwen4-35B-A3B-NVFP4 — Full-40L Multi-Night Continual RL (80 Dense Targets, Zero Coda Bias)

- **Memory & Throughput (RTX PRO 6000 96 GB; these runs used standalone mode next to the live `:8001` server, i.e. the dream held its own copy of the model — the figures below are the dream's extra VRAM on top of that copy)**:
  - `30K` ctx / `3.8K` resp (`12` waking-log OPSD episodes): **`+242.0 MiB`** extra VRAM
  - `169K` ctx / `123K` resp (`119` RLVR seqs — 32× more resp tokens): **`+256.0 MiB`** extra VRAM
  - `500K` ctx / `372K` resp (`323` RLVR seqs — 97× more resp tokens): **`+272.0 MiB`** extra VRAM
  - Stage 2B Method-B throughput: **`368–399 resp tok/s`** across all 40 layers
  - Overlay size: **`6.65 MiB`** (Night 1) → **`13.29 MiB`** (Night 2 stacked via `--init-overlay`; defaults to `≤ 32 MB` via `--max-stacked-rank 64`, configurable up to `128`/`256`/`0`=uncapped), merged in `~5.6s` at startup with **0% serving slowdown**
  - Natural depth allocation (zero artificial caps): **97.7%** of KL budget placed in mid/deep spine (`L15–L34`) on waking-log OPSD; peak SNR in `B5_L25-29` (`Night 1`) and `B6_L30-34` (`Night 2`) on RLVR.

- **Held-Out Unseen Quality (`scale100_test`, 48 Unseen Tasks × `G=8` = 384 Completions Each, Paired Task Bootstrap)**:

| Variant | Tool (24 unseen × 8 = 192) | Code (24 unseen × 8 = 192) | **Overall (384)** | Paired 95% CI / W–L | Blind `eval_gate` (10) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base Qwen4-35B-A3B** | `163/192 (84.90%)` | `108/192 (56.25%)` | `271/384 (70.57%)` | baseline | `9/10 (0.900)` |
| **Tsuki Night 1 (`g8_n1`, `6.65 MiB`)** | `178/192 (92.71%)` **`+7.81 pts`*** | `111/192 (57.81%)` `+1.56 pts` | `289/384 (75.26%)` `+4.69 pts` | `[-1.04%, +10.16%]` · `17W/9L` | **`9/10 (0.920)`** |
| **Tsuki Night 2 On-Policy (`g8_n2`, `13.29 MiB`)** | **`186/192 (96.88%)`** **`+11.98 pts`** (**`9W/0L`**) | **`113/192 (58.85%)`** **`+2.60 pts`** (`8W/6L`) | **`299/384 (77.86%)`** **`+7.29 pts`*** | **`[+1.30%, +13.28%]` · `17W/6L`** | `8/10 (0.840, 0 loops)` |

*\*Statistically significant (paired task bootstrap 95% CI strictly above zero). On Tool, Night 2 achieves **23/24 unseen tasks at 100% (8/8)** with **zero regressions (`9W/0L`, 79% error reduction)** while Code improves monotonically across both nights (`56.25% → 57.81% → 58.85%`).*

### 2. 7-Night Continual RL & Unrelated Forgetting Curve (`Qwen4-35B-A3B-NVFP4`)

To test multi-night continual learning stability and general-knowledge retention across 7 consecutive nights (`N0 → N7`), we trained on **7 strictly disjoint nightly task batches** (`398` unique tasks / `387,092` response tokens across Code, Competition Math, and Tool-schema) and evaluated every night on:
1. **Unseen Held-Out Suite (`104` tasks)**: `40` Code (BigCodeBench + MBPP) + `40` Competition Math (MATH-500 L3–5) + `24` Tool-schema (`G=4` = `416` completions at `N0`, `N6`, `N7`; `G=2` = `208` completions at `N1–N5`).
2. **Unrelated Non-STEM Forgetting Suite (`100` questions, `temperature=0`)**: Stratified `MMLU-Pro` 10-option questions across 8 completely unrelated subjects (`law`, `history`, `philosophy`, `psychology`, `biology`, `economics`, `business`, `health`).

<p align="center">
  <img src="docs/week7_curve.png" alt="7-Night Continual RL & Unrelated Forgetting Curve" width="840" />
</p>

| Night | Train Tokens | Overlay Size | Extra VRAM | Code (`40`) | Math (`40`) | Tool (`24`) | **Held-Out Overall (`104`)** | Δ vs `N0` (`95% CI`, perm `p`) | **Unrelated MMLU-Pro (`100`, Agree)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **N0 (Base, `G=4`)** | — | `0.00 MB` | — | `91.88%` | `86.25%` | `79.17%` | **`86.78%`** (`361/416`) | baseline | **`76/100`** (`100%`) |
| **N1 (`G=2`)** | `70.4K` | `8.31 MB` | **`+274.0 MiB`** | `87.50%` | `85.00%` | `81.25%` | `85.10%` (`177/208`) | `-1.68` (`[-6.01, +2.40]`, `p=0.51`) | **`76/100`** (`98%`) |
| **N2 (`G=2`)** | `71.6K` | `16.62 MB` | **`+274.0 MiB`** | `97.50%` | `88.75%` | `85.42%` | **`91.35%`** (`190/208`) | `+4.57` (`[+0.72, +8.65]`, `p=0.034`) | **`77/100`** (`97%`) |
| **N3 (`G=2`)** | `45.9K` | `24.92 MB` | **`+274.0 MiB`** | `96.25%` | `87.50%` | `89.58%` | **`91.35%`** (`190/208`) | `+4.57` (`[+0.48, +8.65]`, `p=0.046`) | **`76/100`** (`94%`) |
| **N4 (`G=2`)** | `41.0K` | `33.22 MB` | **`+274.0 MiB`** | `93.75%` | `87.50%` | `91.67%` | **`90.87%`** (`189/208`) | `+4.09` (`[+0.72, +7.45]`, `p=0.028`) | **`79/100`** (`93%`) |
| **N5 (`G=2`)** | `81.8K` | `41.52 MB` | **`+274.0 MiB`** | `98.75%` | `90.00%` | `83.33%` | **`91.83%`** (`191/208`) | `+5.05` (`[+1.44, +8.89]`, `p=0.013`) | **`74/100`** (`98%`) |
| **N6 (`r=120`, `G=4`)** | `56.4K` | `49.82 MB` | **`+274.0 MiB`** | `95.00%` | `89.38%` | `88.54%` | **`91.35%`** (`380/416`) | **`+4.57`** (`[+1.68, +7.93]`, **`p=0.0059`**) | **`76/100`** (`94%`) |
| **N7 (`r=140`, `G=4`)** | `20.1K` | `58.12 MB` | **`+274.0 MiB`** | **`95.00%`** | **`89.38%`** | **`90.62%`** | **`91.83%`** (`382/416`) | **`+5.05`** (`[+1.92, +8.41]`, **`p=0.0035`**) | **`76/100`** (`94%`) |
| *N7 (`r=128` SVD ablation, `G=4`)* | `20.1K` | `53.14 MB` | `+274.0 MiB` | `94.38%` | `88.12%` | `84.38%` | `89.66%` (`373/416`) | `+2.88` (`[-0.72, +6.49]`, `p=0.149`) | `76/100` (`94%`) |

Key takeaways:
- **Verified learning on the highest-precision endpoint (`N0 vs N7`, `r=140`, `416` completions each)**: Overall **`+5.05 pts`** (`86.78% → 91.83%`, 95% CI `[+1.92%, +8.41%]`, `17W/4L`, perm `p = 0.0035`); Unseen Tool **`+11.46 pts`** (`79.17% → 90.62%`, `6W/0L`, `p = 0.033`).
- **All-nights pooled (`N1..N7`, `1,456` completions vs `N0 416`, zero post-hoc filtering)**: **`+3.33 pts`** (`86.78% → 90.11%`, 95% CI `[+0.48%, +6.35%]`, perm `p = 0.0308`).
- **Net-zero degradation on unrelated general knowledge**: Non-STEM `MMLU-Pro 100` (`temp=0`) stayed at **`76/100 → 76/100`** across 7 nights (`74–79` range), with **`94/100` exact question-by-question agreement** with base (`+3 / -3` symmetric flips).
- **Exact $O(1)$ extra VRAM**: Identical **`+274.0 MiB`** across all 7 nights regardless of batch token count (`20K–82K`) or cumulative stacked rank (`20 → 140`).
- **In-place GPU merge (`0%` serving slowdown)**: Overlays merge directly into dense weights on GPU at startup / 1.1 s hot-reload, so inference latency and runtime VRAM do not grow with overlay rank.

### 3. Direct Head-to-Head: PyTorch LoRA Dr. GRPO vs. Tsuki Pure-Rust Method-B

Measured apples-to-apples on **Inkling-2-Mini 30B (All 48 Logical Layers)** using the **exact same `198,487` tokens (`128` trajectories, `16` variance groups, `rank=16`)** and evaluated on the exact same SmallTide server (`mean@8`):

| Metric | PyTorch LoRA Dr. GRPO (4 epochs, grad ckpt) | **Tsuki Pure-Rust Method-B (1 pass)** | Difference |
| :--- | :---: | :---: | :---: |
| **Extra Training VRAM** | `+12.84 GiB` (`41.61 GiB` peak) | **`+0.60 GiB`** (`+610 MiB`, `18.48 GiB` peak\*) | **`21.6×` less extra VRAM** |
| **Training Wall Time** | `6,758 s` (`112.6 min` · `1,580 s/epoch`) | **`285.3 s`** (`4.8 min`) | **`23.7×` faster** |
| **Overlay Size** | `17.16 MB` (`126` LoRA targets) | **`6.57 MB`** (`40` LoRA targets) | **`2.6×` smaller** |
| **In-Distribution (`night1`, 144)** | `56.94% → 63.19%` (`+6.25 pts`) | `56.94% → 61.81%` (`+4.86 pts`) | `-1.39 pts` |
| **Held-Out Unseen (`test32`, 256)** | `57.81% → 55.47%` (`-2.34 pts`) | `57.81% → 58.59%` (`+0.78 pts`) | `+3.12 pts` |

*\*`18.48 GiB` peak reflects 100% VRAM-resident MoE experts when running on a 96 GB GPU (`17.88 GiB` full-resident base + `+610 MiB` Tsuki). SmallTide's TideLM pager can stream cold experts from RAM/NVMe for smaller VRAM budgets (fixed non-paged memory is `~4.8 GiB` dense + `+242–274 MiB` Tsuki on Qwen4-35B-A3B, and `~2.2 GiB` dense + `+610 MiB` Tsuki on Inkling-2-Mini; for the measured 16 GB-profile dream see [Sharing the model with the server](#sharing-the-model-with-the-server-tsuki-serve)).*

*Note on Qwen4-35B-A3B PyTorch GRPO: BF16 dequantized weights alone require `~70 GB` VRAM before activations/gradients/optimizer states (cannot fit alongside a live server even on a 96 GB GPU, and OOMs 24–48 GB cards), and no official HuggingFace `modeling_qwen4.py` exists yet — highlighting why native SmallTide × Tsuki (`+242–274 MiB` extra VRAM, pure Rust) unlocks continual RL alongside serving on workstation GPUs.*

- **Inkling-2-Mini `scale100_test` (`mean@8`, 384 completions, `487K` train tokens, `+610 MiB` $O(1)$ VRAM)**: Tool **`+8.33 pts`** (`68.2% → 76.6%`, `95% CI [+1.0%, +17.2%]`, statistically significant).

---

## Try It in 1 Command (1-Night A/B Starter Kit, ~15 min)

Want to reproduce an end-to-end **Before vs. After (1-Night A/B)** continual RL test yourself — with **zero external dataset downloads and zero Python**?

Tsuki ships with bundled verifiable coding & tool-calling suites (`tasks/scale100_train.jsonl`, `tasks/scale100_test.jsonl`, `tasks/specialist_train.jsonl`, `tasks/seed_coding_tool.jsonl`) and a turnkey 1-night A/B script (`examples/try_1night/`):

```bash
# Linux / NVIDIA DGX Spark (quick 15-min A/B demo: 16 train / 16 unseen test, G=4):
chmod +x examples/try_1night/run_1night_ab.sh
./examples/try_1night/run_1night_ab.sh --model-dir ../smalltide/models/Qwen4-35B-A3B-NVFP4

# Full published scale100 A/B benchmark (95 train / 48 unseen test):
./examples/try_1night/run_1night_ab.sh --model-dir ../smalltide/models/Qwen4-35B-A3B-NVFP4 --full
```

```powershell
# Windows PowerShell (quick 15-min A/B demo):
.\examples\try_1night\run_1night_ab.ps1 -ModelDir ..\smalltide\models\Qwen4-35B-A3B-NVFP4

# Full published scale100 A/B benchmark:
.\examples\try_1night\run_1night_ab.ps1 -ModelDir ..\smalltide\models\Qwen4-35B-A3B-NVFP4 -Full
```

It automatically runs: **Base Held-Out Eval (A)** → **Night 1 Rollouts (`tsuki collect`)** → **1-Pass Method-B Dream (`tsuki dream`, `+242–274 MiB` VRAM)** → **1.1 s Hot-Reload** → **After-1-Night Eval (B)** → **Paired Bootstrap 95% CI & Sign Test (`tsuki compare`)**.  
See **[examples/try_1night/README.md](examples/try_1night/README.md)** for standalone SmallTide + Tsuki build instructions and **[docs/DESIGN.md](docs/DESIGN.md)** for the full architecture & mathematical specification.

---

## Quick Install for SmallTide Users (Windows & Linux / DGX Spark)

### Prerequisite — Clone Side-by-Side

Tsuki links directly against SmallTide's native Rust/CUDA engine crates (`../smalltide`):

```bash
git clone https://github.com/raspy135/SmallTide.git smalltide
git clone https://github.com/raspy135/Tsuki.git tsuki
cd tsuki
```

### Step 1 — Run the One-Command Installer

**Windows (PowerShell):**
```powershell
.\install.ps1
```

**Linux x86_64 & ARM64 / NVIDIA DGX Spark (`sm_121`):**
```bash
chmod +x install.sh && ./install.sh
```
*(Live-verified on NVIDIA DGX Spark GB10 `aarch64` Linux: builds in ~57s and runs full-40L Qwen4-35B-A3B Method-B Stage 2B at `249 resp tok/s`, completing a full 20K-token dream in 5.5 minutes.)*

What `install.ps1` / `install.sh` does automatically:
1. Detects your NVIDIA GPU compute capability (`sm_XX`) and builds `target/release/tsuki` (`tsuki.exe` on Windows) — pure Rust, zero Python.
2. Updates `smalltide-cli` (Windows, if not running) with `SMALLTIDE_OVERLAY` & `--overlay` support.
3. Initializes `overlays/`, `skills/`, `reports/`, and `data/waking_logs/`.
4. Wires `SMALLTIDE_OVERLAY=<tsuki>/overlays/current/overlay.safetensors` into your SmallTide `.env.qwen4*` preset (creating a `.bak` backup first). If no dream has run yet, SmallTide gracefully starts with base weights.
5. Registers the nightly job (Windows Task Scheduler `TsukiNightlyDream` or Linux user `crontab`, default `00:00` daily, skips if waking logs had activity within 20 minutes).

Optional flags:
```powershell
# Windows
.\install.ps1 -SmallTideDir C:\path\to\smalltide -DreamTime 02:30 -IdleMins 20
.\install.ps1 -NoSchedule      # Skip Task Scheduler registration
.\install.ps1 -NoEnvPatch      # Don't touch SmallTide .env files
```
```bash
# Linux / DGX Spark
./install.sh --smalltide-dir ../smalltide --dream-time 02:30 --idle-mins 20
./install.sh --no-schedule     # Skip crontab registration
./install.sh --no-env-patch    # Don't touch SmallTide .env files
```

### Step 2 — Start SmallTide with Automatic Overlay Loading

Start the server with **`tsuki serve`** so that dreams can run inside it (it takes the same `.env` preset as `smalltide-cli serve`; run it from the SmallTide folder):
```powershell
cd C:\path\to\smalltide
..\tsuki\target\release\tsuki.exe serve .env.qwen4.rtx-pro-6000
```
Plain `smalltide-cli serve` still works, but then a dream has to load its own copy of the model (standalone mode):
```powershell
.\target\release\smalltide-cli.exe serve .env.qwen4.rtx-pro-6000
```
Or pass `--overlay auto` (or an explicit path) on the CLI at any time:
```powershell
.\target\release\smalltide-cli.exe serve .env.qwen4.rtx-pro-6000 --overlay auto
```
At startup you will see:
```text
[qwen4-overlay] Applied 50/50 LoRA deltas from ...\overlays\current\overlay.safetensors in 5603 ms
```
Overlays are merged directly into the weights before BF16 upload / FP8 row quantization — **0% runtime inference overhead**. Whenever a nightly dream promotes a new overlay (or you run `tsuki rollback`), Tsuki automatically calls SmallTide's **`POST /v1/overlay/reload`** endpoint to hot-swap all 80 dense targets directly on GPU in **~1.1 seconds** with **zero downtime** and no server restart needed.

### Step 3 — Route Daytime Traffic Through the Waking-Log Proxy (Optional, for Overnight Self-Distillation)

```powershell
.\tsuki-proxy.cmd
```
Point your agent/client at `http://127.0.0.1:8000` (which forwards cleanly to SmallTide on `:8001`). Add `#nolearn` to any message you want excluded; PII (emails, paths, API keys) is automatically redacted during distillation.

---

## Everyday CLI Commands

```powershell
# Check active overlay, version history, skills count & idle status
.\target\release\tsuki.exe status

# Run a full overnight cycle manually right now (distill -> self-distill -> Method-B dream -> Eval Gate -> promote)
.\run-tonight.cmd
# Or explicitly:
.\target\release\tsuki.exe sleep --opsd --auto-promote --consolidate-skills

# View or consolidate self-distilled skills (skills/DISTILLED_SKILLS.md & QUICK_DREAM_PROMPT.md)
.\target\release\tsuki.exe skills show
.\target\release\tsuki.exe skills consolidate --base-url http://127.0.0.1:8001 --model qwen4-35b-a3b

# Atomically roll back to the previous overlay version (14-generation history)
.\target\release\tsuki.exe rollback

# Manage Windows nightly schedule
.\target\release\tsuki.exe schedule status
.\target\release\tsuki.exe schedule install --time 00:00 --idle-mins 20
.\target\release\tsuki.exe schedule uninstall
```

---

## Manual Training with Custom Datasets

You don't have to rely only on daytime proxy logs — you can feed your own JSONL datasets directly into Tsuki at any time.

### Option A — Bring Your Own Scored Rollouts or Preference Pairs (`--rollouts`)

Provide a JSONL file where each line is a scored completion grouped by `task_id` (requires at least one positive and one negative sample per `task_id`, e.g., RLVR pass/fail groups or DPO-style chosen/rejected pairs):

```json
{"task_id": "t1", "messages": [{"role": "user", "content": "Write fizzbuzz in Rust."}], "content": "fn main() { ... }", "passed": true, "reward": 1.0}
{"task_id": "t1", "messages": [{"role": "user", "content": "Write fizzbuzz in Rust."}], "content": "broken code", "passed": false, "reward": 0.0}
```

Optional fields per row: `"tools"` (OpenAI tool schemas), `"reasoning_content"` (thinking trace), `"tool_calls"` (OpenAI tool call array), and `"finish_reason"` (rows with `"finish_reason": "length"` are automatically filtered out). Nested `{"task_id": "t1", "messages": [...], "samples": [...]}` format is also supported.

Run a single-pass full-40L closed-form dream directly on your file:

```powershell
.\target\release\tsuki.exe dream `
  --model-dir "C:\path\to\smalltide\models\Qwen4-35B-A3B-NVFP4" `
  --rollouts .\my_rollouts.jsonl `
  --out .\overlays\custom_run\overlay.safetensors
```

To continue training on top of an existing overlay (multi-round RL, auto-compressed to `≤ 32 MB`), add `--init-overlay .\overlays\custom_run\overlay.safetensors`.

### Option B — Generate & Auto-Verify Rollouts from Your Own Task Suite (`collect` → `dream`)

If you have prompts with automated tests (`python_test`, `rust_test`, `tool_schema`, `json_schema`, `exact_match`), Tsuki can sample rollouts from SmallTide (or any OpenAI-compatible server), verify them in pure Rust, and train in two commands:

```json
{"id": "my_py_1", "verifier": "python_test", "messages": [{"role": "user", "content": "Write `def add(a, b): ...`"}], "test_code": "assert add(2, 3) == 5"}
{"id": "my_tool_1", "verifier": "tool_schema", "messages": [{"role": "user", "content": "Read src/main.rs"}], "tools": [...], "require_tool_call": true, "expected_tool": "fs_read", "expected_args": {"path": "src/main.rs"}}
```

```powershell
.\target\release\tsuki.exe collect `
  --base-url http://127.0.0.1:8001 --model qwen4-35b-a3b `
  --tasks .\my_tasks.jsonl --out .\data\my_rollouts.jsonl -G 4 --max-tokens 3072

.\target\release\tsuki.exe dream `
  --model-dir "C:\path\to\smalltide\models\Qwen4-35B-A3B-NVFP4" `
  --rollouts .\data\my_rollouts.jsonl `
  --out .\overlays\custom_run\overlay.safetensors
```

### Option C — Self-Distillation / Hindsight Episodes (`--opsd-tasks`)

Feed curated prompt + `observed_response` + `skill_rule` / `hindsight_note` episodes for On-Policy Self-Distillation (optionally combined with `--rollouts` via `--hybrid-rlvr`):

```powershell
.\target\release\tsuki.exe dream `
  --model-dir "C:\path\to\smalltide\models\Qwen4-35B-A3B-NVFP4" `
  --opsd-tasks .\my_opsd.jsonl `
  --out .\overlays\custom_opsd\overlay.safetensors
```

### Load Your Custom Overlay in SmallTide

```powershell
# Load directly without touching overlays\current
.\smalltide-cli.exe serve .env.qwen4.rtx-pro-6000 --overlay C:\path\to\tsuki\overlays\custom_run\overlay.safetensors
```

Or copy it to `overlays\current\overlay.safetensors` to use `--overlay auto`.

---

## Architecture Overview

> Full mathematical derivation, layer targets, and hardware profiles: **[docs/DESIGN.md](docs/DESIGN.md)**

1. **Waking-Log Reverse Outcome Linker (`distiller.rs`) & Local AI Self-Distillation (`self_distill.rs`)**:
   - Single-pass reverse-chronological `tool_call_id` linking detects `user_correction`, `tool_recovery`, `tool_failure`, `tool_success`, and `loop_retry_abort` episodes in `< 0.1s`, redacts PII / `#nolearn`, and uses the local model to distill reusable skills (`skills/DISTILLED_SKILLS.md`) and clean hindsight guidance.
2. **Method-B Full-Layer Token-Local VJP + Null-Space Woodbury (`dream_qwen4.rs` / `dream.rs`)**:
   - **Phase 0**: On-GPU Canary null-space basis `U0` protecting general capabilities.
   - **Stage 1**: On-GPU null-space activation sketch `Q_l` + exact Top-64 sparse unembed & `final_hc_mixer` pullback.
   - **Stage 2B**: Exact per-layer Token-Local VJP (cuts $O(T^2)$ attention backward; keeps exact Shared Expert + NVFP4 Top-8 MoE + Hyper-Connection VJP) + closed-form Woodbury solve + Eckart-Young SVD rank compression.
   - **Stage 3 & 4**: Symmetric 8-block Equal-KL Method X QP + Hard Canary KL Ray Line Search + Live-Route MoE Audit.
3. **Versioned Overlay Store & Eval Gate (`store.rs`, `overlay.rs`)**:
   - Automatic KL / regression gating, configurable Eckart-Young SVD stacking cap (`--max-stacked-rank 64` default `≤ 32 MB`, or `128`/`256`/`0`=uncapped), 14-generation auto-rotation, Markdown morning reports (`reports/<version>.md`), and instant atomic `tsuki rollback`.

### Why Extra VRAM Is $O(1)$ in Dataset Token Count $N$

Standard backprop RL / LoRA GRPO stores per-layer forward activations across sequence length $T$ (and optimizer states $2 \times$ trainable parameters) across multiple epochs. Tsuki avoids both:

1. **Chunk-local streaming ($O(C)$ activation scratch, $C = 256$)**: Each trajectory is processed in fixed chunks of $C = 256$ tokens. Because Method-B cuts cross-token attention backward ($O(T^2)$), each chunk's per-layer VJP (`L39 → L0`) runs immediately and reuses the same GPU scratch buffers before the next chunk begins.
2. **Fixed-size sufficient statistics ($O(1)$ in $N$)**: Across all $N$ dataset tokens and all sequences, Tsuki accumulates only fixed-shape matrices per target $(d_{\text{out}}, d_{\text{in}})$ in the Canary null-space basis $Q \in \mathbb{R}^{d_{\text{in}} \times k}$ ($k = 64$):
   $$G = \sum_{t=1}^{N} w_t\, x_t^{(Q)} {x_t^{(Q)}}^\top \in \mathbb{R}^{k \times k}, \qquad R = \sum_{t=1}^{N} a_t w_t\, \delta y_t\, {x_t^{(Q)}}^\top \in \mathbb{R}^{d_{\text{out}} \times k}$$
   Neither $G$ nor $R$ grows with dataset size $N$, and solving $(G + \lambda I) C^\top = R^\top$ requires no Adam momentum/variance buffers.
3. **Total extra Dream VRAM** is therefore strictly independent of dataset token count $N$:
   $$\text{VRAM}_{\text{extra}} = \underbrace{\sum_{\ell, m} \left(k^2 + d_{\text{out}} k + d_{\text{in}} k\right) \cdot 4\text{ B}}_{\text{fixed stats } (G, R, Q) \approx 54\text{ MiB on Qwen4 80 targets}} + \underbrace{\mathcal{O}(C \cdot d_{\text{model}})}_{\text{reusable chunk VJP scratch } \approx 188\text{ MiB}}$$
   *(The small `+242 MiB → +272 MiB` step between our `30K` and `500K` runs came solely from raising `--max-seq-len` from `2560` to `3584` for the single longest sequence's KV/sketch slice, not from the `16×–97×` increase in total tokens $N$.)*

---

## Limitations & Ongoing Work

- **Ceiling effects on high-baseline suites**: On the 7-night benchmark above, base Qwen4-35B-A3B already scored `91.88%` on Code (`BigCodeBench + MBPP`) and `86.25%` on `MATH-500 L3–5`, so most improvement appeared as a step-up by Night 2 followed by a high plateau (`91.35%–91.83%`). A lower-baseline (`~50%`) 7-night continual-climb evaluation on harder LiveCodeBench Medium + Omni-MATH tasks with a pre-registered task-clustered slope test is currently running.
- **Long-horizon overlay compression**: Uncompressed rank stacking (`--max-stacked-rank 0`) reached `91.83%` at `N7 (r=140, 58.1 MB)` whereas unweighted Frobenius SVD compression at `r=128` scored `89.66%` (`-2.16 pts` directional gap). Because overlays merge directly into dense weights on GPU (`0%` serving slowdown regardless of rank, and dense delta size is strictly bounded by matrix dimensions), uncapped stacking works well across weeks; activation/Fisher-weighted SVD compression for multi-month budgets is planned.
- **Single-seed / engine scope**: Current multi-night runs are single-seed on `Qwen4-35B-A3B` and `Inkling-2-Mini 30B` via SmallTide. Multi-seed replications and lightweight overlay/tap adapters for additional inference engines are on the roadmap.

---

## License

MIT
