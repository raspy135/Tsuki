"""Full end-to-end Tsuki midnight sleep-cycle orchestrator (`tsuki sleep`)."""

from __future__ import annotations

import datetime as _dt
import json
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import TsukiConfig
from .dreams import distill_waking_logs
from .gate import EvalMetrics, GateDecision, decide_promotion, evaluate_server, write_morning_report
from .overlay import OverlayStore, bake_inkling2_overlay
from .rollout import ServerLifecycle, collect_rollouts, load_tasks
from .trainers import train_hf_peft_grpo, train_inkling2_grpo


def _overlay_env(overlay_path: Path | None) -> dict[str, str]:
    """Builds `SMALLTIDE_OVERLAY` env override using an absolute path (or empty string to disable)."""
    if overlay_path is None:
        return {"SMALLTIDE_OVERLAY": ""}
    return {"SMALLTIDE_OVERLAY": str(overlay_path.resolve())}


def _write_error_report(reports_dir: str | Path, run_id: str, exc: Exception) -> Path:
    rdir = Path(reports_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    out = rdir / f"{run_id}.md"
    lines = [
        f"# Tsuki Morning Report — `{run_id}`",
        "",
        f"- **Date (UTC):** `{_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}`",
        "- **Decision:** **ERROR (Restored Previous Overlay)**",
        f"- **Error:** `{type(exc).__name__}: {exc}`",
        "",
        "```text",
        traceback.format_exc().strip(),
        "```",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def run_sleep_cycle(cfg: TsukiConfig, *, dry_run: bool = False) -> dict[str, Any]:
    """Executes one complete unattended overnight RL cycle:

    1. Load seed RLVR tasks + distill waking-log dreams.
    2. Measure baseline held-out Eval Gate (against active overlay).
    3. Collect `G` rollouts/task concurrently via OpenAI server + score with RLVR verifiers.
    4. Stop server to free GPU VRAM -> run Dr. GRPO overlay trainer (`inkling2` or `hf_peft`).
    5. Restart server with candidate overlay -> run held-out Eval Gate.
    6. Atomically promote if all gates pass (or restore previous overlay) + write morning report.
    """
    store = OverlayStore(cfg.overlay.dir)
    srv = ServerLifecycle(cfg.rollout)
    prev_overlay = store.active_overlay_file()

    # 1. Assemble task pool (seed RLVR + distilled daytime dreams)
    tasks = load_tasks(cfg.tasks_files)
    dreams = distill_waking_logs(cfg.dreams)
    combined = (dreams + tasks)[: cfg.max_tasks_per_night]
    if dry_run:
        run_id = _dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        print(
            f"[tsuki-sleep] dry-run run={run_id} tasks={len(combined)} (dreams={len(dreams)}, seed={len(tasks)})",
            flush=True,
        )
        return {"run_id": run_id, "dry_run": True, "tasks": len(combined), "dreams": len(dreams)}

    run_id, cand_dir = store.new_candidate_dir()
    print(
        f"[tsuki-sleep] run={run_id} tasks={len(combined)} (dreams={len(dreams)}, seed={len(tasks)})",
        flush=True,
    )

    # 2. Ensure inference server is up & capture baseline eval
    if not srv.is_healthy() and cfg.rollout.start_cmd:
        srv.start(extra_env=_overlay_env(prev_overlay))

    baseline_metrics = None
    if Path(cfg.gate.eval_tasks).exists():
        print("[tsuki-sleep] Evaluating baseline held-out gate...", flush=True)
        baseline_metrics = evaluate_server(cfg.rollout, cfg.gate.eval_tasks)
        print(
            f"[tsuki-sleep] Baseline: pass={baseline_metrics.pass_rate:.1%} "
            f"reward={baseline_metrics.mean_reward:.4f} loops={baseline_metrics.loop_rate:.2%}",
            flush=True,
        )

    # 3. Collect rollouts & score with deterministic RLVR verifiers
    rollouts_path = cand_dir / "rollouts.jsonl"
    groups = collect_rollouts(cfg.rollout, combined, out_jsonl=rollouts_path)
    group_dicts = [g.to_dict() for g in groups]

    # 4. Stop inference server -> free GPU VRAM -> train Dr. GRPO overlay
    #    Always restore SmallTide with `prev_overlay` in `finally` if anything fails!
    server_stopped = False
    try:
        if cfg.rollout.stop_cmd or cfg.rollout.start_cmd:
            srv.stop()
            server_stopped = True

        if cfg.trainer.backend == "inkling2":
            overlay_out = cand_dir / "overlay.safetensors"
            summary = train_inkling2_grpo(cfg.trainer, group_dicts, overlay_out, prev_overlay=prev_overlay)
            if summary.optimizer_steps > 0 and cfg.overlay.bake_dir:
                bake_inkling2_overlay(cfg.trainer.model_dir, overlay_out, cfg.overlay.bake_dir)
        elif cfg.trainer.backend == "hf_peft":
            adapter_out = cand_dir / "peft_adapter"
            summary = train_hf_peft_grpo(
                cfg.trainer,
                group_dicts,
                adapter_out,
                prev_adapter_dir=prev_overlay,
                export_gguf_script=cfg.overlay.export_gguf_script,
            )
            overlay_out = adapter_out
        else:
            raise ValueError(f"Unknown trainer backend: {cfg.trainer.backend}")

        # If all rollout groups had zero variance (0 optimizer steps), skip candidate eval & restore cleanly
        if summary.optimizer_steps == 0:
            if cfg.rollout.start_cmd:
                srv.start(extra_env=_overlay_env(prev_overlay))
                server_stopped = False
            fallback_metrics = baseline_metrics or EvalMetrics(
                tasks=0, pass_rate=0.0, mean_reward=0.0, loop_rate=0.0, max_tok_rate=0.0, by_verifier={}
            )
            decision = GateDecision(
                promoted=False,
                reasons=["0 optimizer steps (no reward variance across rollout groups); kept previous overlay"],
                baseline=baseline_metrics,
                candidate=fallback_metrics,
            )
            store.write_manifest(run_id, {
                "run_id": run_id,
                "parent_overlay": store.active_id(),
                "train": asdict(summary),
                "promoted": False,
                "reasons": decision.reasons,
            })
            report_path = write_morning_report(cfg.gate.reports_dir, run_id, asdict(summary), decision)
            print(f"[tsuki-sleep] SKIPPED overlay {run_id} (0 optimizer steps) -> report: {report_path}", flush=True)
            return {
                "run_id": run_id,
                "promoted": False,
                "reasons": decision.reasons,
                "report": str(report_path),
                "train": asdict(summary),
            }

        # 5. Restart server with candidate overlay -> run held-out Eval Gate
        if cfg.rollout.start_cmd:
            srv.start(extra_env=_overlay_env(overlay_out))
            server_stopped = False
        cand_metrics = evaluate_server(cfg.rollout, cfg.gate.eval_tasks)
        decision = decide_promotion(cfg.gate, cand_metrics, baseline_metrics, mean_kl=summary.mean_kl)

        store.write_manifest(run_id, {
            "run_id": run_id,
            "parent_overlay": store.active_id(),
            "train": asdict(summary),
            "promoted": decision.promoted,
            "reasons": decision.reasons,
        })
        report_path = write_morning_report(cfg.gate.reports_dir, run_id, asdict(summary), decision)

        if decision.promoted:
            store.promote(run_id)
            print(f"[tsuki-sleep] PROMOTED overlay {run_id} -> report: {report_path}", flush=True)
        else:
            print(
                f"[tsuki-sleep] REJECTED overlay {run_id} ({'; '.join(decision.reasons)}) -> report: {report_path}",
                flush=True,
            )
            # Restore previous server overlay cleanly if we manage lifecycle
            if cfg.rollout.start_cmd:
                srv.stop()
                server_stopped = True
                srv.start(extra_env=_overlay_env(prev_overlay))
                server_stopped = False

        return {
            "run_id": run_id,
            "promoted": decision.promoted,
            "reasons": decision.reasons,
            "report": str(report_path),
            "train": asdict(summary),
        }
    except Exception as exc:
        report_path = _write_error_report(cfg.gate.reports_dir, run_id, exc)
        print(f"[tsuki-sleep] ERROR during run {run_id}: {exc} -> report: {report_path}", flush=True)
        raise
    finally:
        if server_stopped and cfg.rollout.start_cmd:
            try:
                print("[tsuki-sleep] Restoring inference server with previous overlay...", flush=True)
                srv.start(extra_env=_overlay_env(prev_overlay))
            except Exception as restart_exc:
                print(f"[tsuki-sleep] CRITICAL: failed to restore inference server: {restart_exc}", flush=True)
