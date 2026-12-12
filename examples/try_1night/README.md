# 1-Night A/B Starter Kit (Try Tsuki End-to-End in ~15 Minutes)

This starter kit lets anyone build **SmallTide + Tsuki** standalone and run a complete, reproducible **Before vs. After (1-Night A/B)** continual RL test using the datasets bundled right inside `tasks/` — **no external dataset downloads and zero Python required**.

## What the Script Does Automatically

1. **Health Check**: Verifies your live SmallTide server (`http://127.0.0.1:8001` by default) is up and resets it to clean **Base weights** via `POST /v1/overlay/reload`.
2. **A — Baseline Eval (`before_eval.jsonl`)**: Runs `tsuki collect` on held-out unseen coding & tool-calling tasks (`tasks/scale100_test.jsonl`, default `16` tasks × `G=4` = `64` completions; pass `--full` for all `48` tasks).
3. **Collect Night 1 Rollouts (`train_rollouts.jsonl`)**: Runs `tsuki collect` on disjoint training tasks (`tasks/scale100_train.jsonl`, default `16` tasks × `G=4` = `64` completions; pass `--full` for all `95` tasks) and scores them deterministically in pure Rust (`code_sandbox` + `tool_schema`).
4. **Dream (`overlay.safetensors`)**: Runs a single-pass full-40L Method-B Woodbury update (`tsuki dream`), printing exact **extra VRAM (`+242–274 MiB`)**, wall time, and Canary `live_KL` safety check.
5. **Hot-Reload (`~1.1 s`, 0 downtime)**: Loads the freshly trained `~8 MB` overlay straight onto your running SmallTide server via `POST /v1/overlay/reload`.
6. **B — After-1-Night Eval (`after_eval.jsonl`)**: Evaluates the exact same held-out tasks with the exact same RNG seed.
7. **Paired Statistical A/B Report**: Runs `tsuki compare --a before_eval.jsonl --b after_eval.jsonl` to report Before vs. After pass rate, **paired task-bootstrap 95% CI**, Wins/Losses, and exact sign-test `p`-value.

---

## Step 1 — Build SmallTide + Tsuki Standalone

### Prerequisites
- Rust toolchain (`rustup` / `cargo` 1.80+)
- NVIDIA CUDA Toolkit (`nvcc` in `PATH`) & an NVIDIA GPU (`16–96 GB` VRAM, or NVIDIA DGX Spark GB10)
- A SmallTide-compatible checkpoint (e.g., `Qwen4-35B-A3B-NVFP4` or `Inkling-2-Mini`)

### Clone & Build

```bash
git clone https://github.com/raspy135/SmallTide.git smalltide
git clone https://github.com/raspy135/Tsuki.git tsuki

# 1. Build SmallTide server
cd smalltide
cargo build --release -p smalltide-cli --features cuda

# 2. Build Tsuki (auto-detects GPU sm_XX)
cd ../tsuki
# Linux / DGX Spark:
chmod +x install.sh && ./install.sh --no-schedule --no-env-patch
# Windows PowerShell:
# .\install.ps1 -NoSchedule -NoEnvPatch
```

### Start SmallTide Server (Terminal 1)

```bash
cd ../smalltide
# `tsuki serve` is the SmallTide server plus the endpoint that lets the dream run inside it
# (same .env presets as `smalltide-cli serve`; run it from the SmallTide folder).
# Linux / DGX Spark example:
../tsuki/target/release/tsuki serve .env.qwen4.dgx-spark
# Windows example:
# ..\tsuki\target\release\tsuki.exe serve .env.qwen4.rtx-pro-6000
```

---

## Step 2 — Run the 1-Night A/B Test (Terminal 2)

### Linux / NVIDIA DGX Spark (`bash`)
```bash
cd tsuki
chmod +x examples/try_1night/run_1night_ab.sh

# Quick 15-minute A/B demo (16 train / 16 unseen test, G=4):
./examples/try_1night/run_1night_ab.sh --model-dir ../smalltide/models/Qwen4-35B-A3B-NVFP4

# Full published scale100 A/B benchmark (95 train / 48 unseen test, G=4):
./examples/try_1night/run_1night_ab.sh --model-dir ../smalltide/models/Qwen4-35B-A3B-NVFP4 --full
```

### Windows (`PowerShell`)
```powershell
cd tsuki

# Quick 15-minute A/B demo (16 train / 16 unseen test, G=4):
.\examples\try_1night\run_1night_ab.ps1 -ModelDir ..\smalltide\models\Qwen4-35B-A3B-NVFP4

# Full published scale100 A/B benchmark (95 train / 48 unseen test, G=4):
.\examples\try_1night\run_1night_ab.ps1 -ModelDir ..\smalltide\models\Qwen4-35B-A3B-NVFP4 -Full
```

### Optional Flags

| Flag (`.sh` / `.ps1`) | Default | Description |
| :--- | :--- | :--- |
| `--base-url` / `-BaseUrl` | `http://127.0.0.1:8001` | Running SmallTide OpenAI server URL |
| `--model` / `-Model` | `qwen4-35b-a3b` | Served model ID |
| `--model-dir` / `-ModelDir` | `../smalltide/models/Qwen4-35B-A3B-NVFP4` | Local checkpoint directory for `tsuki dream` |
| `--group-size` / `-GroupSize` | `4` | Rollouts `G` per task |
| `--concurrency` / `-Concurrency` | `4` | Parallel request lanes (match your SmallTide slot count) |
| `--full` / `-Full` | `off` (`16` tasks each) | Run all `95` train & `48` unseen test tasks in `tasks/scale100_*.jsonl` |
| `--keep-overlay` / `-KeepOverlay` | `off` (restores base at end) | Keep the newly trained overlay loaded on SmallTide after the test |

---

## Bundled Experiment Datasets (`tasks/`)

All task files are included directly in this repository — zero external downloads required:

| File | Tasks | Description |
| :--- | :---: | :--- |
| `tasks/seed_coding_tool.jsonl` | `6` | Ultra-fast smoke test (4 Python coding + 2 JSON tool-call tasks) |
| `tasks/eval_gate.jsonl` | `10` | Canary & anti-loop regression gate |
| `tasks/specialist_train.jsonl` / `specialist_test32.jsonl` | `24` / `32` | Compact specialist coding & tool-use train/test split |
| `tasks/scale100_train.jsonl` / `scale100_test.jsonl` | `95` / `48` | Full published Code + Tool-Schema RLVR train/unseen-test benchmark |

> **Low-VRAM GPUs (16–24 GB):** with the server started by `tsuki serve`, the dream runs inside it on the model that is already loaded (`+242–274 MiB`, no second copy), so nothing has to be stopped. If the server was started with plain `smalltide-cli serve`, the dream loads its own copy of the model: stop SmallTide after Step 3 (`tsuki collect`), run `tsuki dream`, and restart SmallTide with `--overlay runs/try_1night/overlay.safetensors` before Step 6.
