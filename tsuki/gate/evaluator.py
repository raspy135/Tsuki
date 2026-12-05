"""Held-out regression Eval Gate and morning Markdown reporter."""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..config import GateConfig, RolloutConfig
from ..rollout import collect_rollouts, load_tasks
from ..verifiers.anti_loop import detect_loop_details
from ..verifiers.base import completion_full_text


@dataclass
class EvalMetrics:
    tasks: int
    pass_rate: float
    mean_reward: float
    loop_rate: float
    max_tok_rate: float
    by_verifier: dict[str, dict[str, float]]


@dataclass
class GateDecision:
    promoted: bool
    reasons: list[str]
    baseline: EvalMetrics | None
    candidate: EvalMetrics


def evaluate_server(
    rollout_cfg: RolloutConfig,
    eval_tasks_path: str | Path,
    *,
    temperature: float = 0.0,
) -> EvalMetrics:
    """Runs deterministic (`temp=0`, `G=1`) held-out evaluation against the live inference server."""
    tasks = load_tasks([eval_tasks_path])
    if not tasks:
        return EvalMetrics(tasks=0, pass_rate=0.0, mean_reward=0.0, loop_rate=0.0, max_tok_rate=0.0, by_verifier={})

    eval_cfg = RolloutConfig(**{**rollout_cfg.__dict__, "group_size": 1, "temperature": temperature})
    groups = collect_rollouts(eval_cfg, tasks, group_size=1, base_seed=9000)

    n = len(groups)
    passed = 0
    rewards: list[float] = []
    loops = 0
    max_toks = 0
    buckets: dict[str, list[tuple[bool, float]]] = {}

    for g in groups:
        s = g.samples[0]
        passed += int(s.passed)
        rewards.append(s.reward)
        is_loop, _ = detect_loop_details(completion_full_text({"content": s.content, "reasoning_content": s.reasoning_content}))
        loops += int(is_loop)
        max_toks += int(s.finish_reason == "length")
        buckets.setdefault(g.verifier, []).append((s.passed, s.reward))

    by_v = {
        k: {
            "count": float(len(v)),
            "pass_rate": round(sum(int(p) for p, _ in v) / len(v), 4),
            "mean_reward": round(sum(r for _, r in v) / len(v), 4),
        }
        for k, v in buckets.items()
    }
    return EvalMetrics(
        tasks=n,
        pass_rate=round(passed / n, 4),
        mean_reward=round(sum(rewards) / n, 4),
        loop_rate=round(loops / n, 4),
        max_tok_rate=round(max_toks / n, 4),
        by_verifier=by_v,
    )


def decide_promotion(
    gate_cfg: GateConfig,
    candidate: EvalMetrics,
    baseline: EvalMetrics | None,
    *,
    mean_kl: float = 0.0,
) -> GateDecision:
    reasons: list[str] = []
    ok = True

    if candidate.loop_rate > gate_cfg.max_loop_rate:
        ok = False
        reasons.append(f"loop_rate {candidate.loop_rate:.2%} > ceiling {gate_cfg.max_loop_rate:.2%}")
    if mean_kl > gate_cfg.max_mean_kl:
        ok = False
        reasons.append(f"mean_kl {mean_kl:.4f} > ceiling {gate_cfg.max_mean_kl:.4f}")

    if baseline is not None and baseline.tasks > 0:
        pass_delta = candidate.pass_rate - baseline.pass_rate
        rew_delta = candidate.mean_reward - baseline.mean_reward
        if pass_delta < gate_cfg.min_pass_delta:
            ok = False
            reasons.append(f"pass_rate delta {pass_delta:+.2%} < {gate_cfg.min_pass_delta:+.2%}")
        elif pass_delta == 0.0 and rew_delta < gate_cfg.min_reward_delta:
            ok = False
            reasons.append(f"pass_rate tied and reward delta {rew_delta:+.4f} < {gate_cfg.min_reward_delta:+.4f}")
        else:
            reasons.append(f"pass_rate {baseline.pass_rate:.1%} -> {candidate.pass_rate:.1%} ({pass_delta:+.1%}), reward {rew_delta:+.4f}")
    else:
        reasons.append(f"initial overlay pass_rate={candidate.pass_rate:.1%}, loop_rate={candidate.loop_rate:.2%}")

    return GateDecision(promoted=ok, reasons=reasons, baseline=baseline, candidate=candidate)


def write_morning_report(
    reports_dir: str | Path,
    run_id: str,
    train_summary: dict[str, Any],
    decision: GateDecision,
) -> Path:
    rdir = Path(reports_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    out = rdir / f"{run_id}.md"
    status = "PROMOTED" if decision.promoted else "REJECTED (Kept Previous Overlay)"
    b = decision.baseline
    c = decision.candidate
    lines = [
        f"# Tsuki Morning Report — `{run_id}`",
        "",
        f"- **Date (UTC):** `{_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}`",
        f"- **Decision:** **{status}**",
        f"- **Reasons:** {'; '.join(decision.reasons)}",
        "",
        "## Training Summary",
        "",
        f"- Backend: `{train_summary.get('backend')}`",
        f"- Groups used: `{train_summary.get('used_groups')}/{train_summary.get('total_groups')}` ({train_summary.get('used_samples')} samples)",
        f"- Optimizer steps: `{train_summary.get('optimizer_steps')}` ({train_summary.get('elapsed_secs')}s)",
        f"- Mean rollout reward: `{train_summary.get('mean_reward', 0.0):.4f}`",
        f"- Mean KL vs base: `{train_summary.get('mean_kl', 0.0):.5f}` | Clip frac: `{train_summary.get('clip_frac', 0.0):.2%}` | Max `|dW|/|W|`: `{train_summary.get('max_delta_ratio', 0.0):.4f}`",
        "",
        "## Held-Out Eval Gate",
        "",
        "| Metric | Baseline | Candidate |",
        "|---|---:|---:|",
        f"| Pass Rate | {f'{b.pass_rate:.1%}' if b else '—'} | **{c.pass_rate:.1%}** |",
        f"| Mean Reward | {f'{b.mean_reward:.4f}' if b else '—'} | **{c.mean_reward:.4f}** |",
        f"| Loop Rate | {f'{b.loop_rate:.2%}' if b else '—'} | **{c.loop_rate:.2%}** |",
        f"| Max-Tokens Rate | {f'{b.max_tok_rate:.2%}' if b else '—'} | **{c.max_tok_rate:.2%}** |",
        "",
        "```json",
        json.dumps(asdict(decision), indent=2),
        "```",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
