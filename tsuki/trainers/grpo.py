"""Core Dr. GRPO / Clipped Surrogate + Schulman k3 KL loss primitives."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class TrainSummary:
    backend: str
    overlay_path: str
    total_groups: int
    used_groups: int
    used_samples: int
    optimizer_steps: int
    mean_reward: float
    mean_pg_loss: float
    mean_kl: float
    clip_frac: float
    max_delta_ratio: float
    elapsed_secs: float


def compute_group_advantages(rewards: list[float], min_std: float = 0.02) -> list[float] | None:
    """Dr. GRPO group-mean-centered advantages with dynamic variance filtering.

    Returns `None` when reward variance is below `min_std` (all-pass or all-fail groups),
    avoiding zero-signal gradient noise.
    """
    n = len(rewards)
    if n < 2:
        return None
    mean_r = sum(rewards) / n
    var = sum((r - mean_r) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std < min_std:
        return None
    return [r - mean_r for r in rewards]


def render_completion_text(sample: dict[str, Any]) -> str:
    """Reconstructs the exact assistant completion text (thinking + content + XML tool calls)."""
    parts: list[str] = []
    rc = str(sample.get("reasoning_content") or "").strip()
    if rc:
        parts.append(f"<think>\n{rc}\n</think>\n")
    ct = str(sample.get("content") or "")
    if ct:
        parts.append(ct)
    tcs = sample.get("tool_calls") or []
    if tcs and "<tool_call>" not in ct:
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args_obj = json.loads(args)
                except Exception:
                    args_obj = args
            else:
                args_obj = args
            blob = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
            parts.append(f"\n<tool_call>\n{blob}\n</tool_call>")
    return "".join(parts)


def render_chatml_prompt(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
    """Fallback ChatML renderer when a tokenizer has no Jinja chat_template."""
    chunks: list[str] = []
    if tools:
        t_json = json.dumps(tools, ensure_ascii=False)
        chunks.append(f"<|im_start|>system\nAvailable tools:\n{t_json}<|im_end|>\n")
    for m in messages:
        role = str(m.get("role") or "user")
        content = m.get("content")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        chunks.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def chunked_token_logprobs(
    logits_chunk_fn: Callable[[Any], Any],
    target_ids: Any,
    *,
    positions: Any,
    chunk_size: int = 128,
) -> Any:
    """Computes per-token log-probabilities at `positions` in memory-safe chunks.

    `logits_chunk_fn(pos_slice)` returns `[chunk_len, vocab]` float32 logits.
    `target_ids` is `[len(positions)]` int64 tensor on the same device.
    """
    import torch
    import torch.nn.functional as F

    out = []
    n = int(target_ids.shape[0])
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        logits = logits_chunk_fn(positions[start:end]).float()
        lse = torch.logsumexp(logits, dim=-1)
        chosen = logits.gather(-1, target_ids[start:end].unsqueeze(-1)).squeeze(-1)
        out.append(chosen - lse)
    return torch.cat(out, dim=0) if out else target_ids.new_zeros((0,), dtype=torch.float32)


def dr_grpo_loss(
    new_lp: Any,
    old_lp: Any,
    ref_lp: Any,
    advantage: float,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_beta: float = 0.06,
) -> tuple[Any, float, float, float]:
    """DAPO/Dr. GRPO asymmetric clipped surrogate + Schulman k3 non-negative KL penalty.

    Returns `(loss_tensor, pg_loss_scalar, kl_scalar, clip_fraction)`.
    """
    import torch

    log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    surr1 = ratio * advantage
    surr2 = clipped * advantage
    pg_loss = -torch.minimum(surr1, surr2).mean()

    # Schulman k3 unbiased non-negative KL(pi_theta || pi_ref)
    kl_diff = (ref_lp - new_lp).clamp(-10.0, 10.0)
    kl = (torch.exp(kl_diff) - kl_diff - 1.0).mean()

    loss = pg_loss + kl_beta * kl
    clip_frac = float(((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float().mean().item())
    return loss, float(pg_loss.item()), float(kl.item()), clip_frac
