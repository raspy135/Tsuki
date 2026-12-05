"""Flagship Inkling-2-Mini BF16 dense+controller GRPO trainer & overlay exporter.

Reuses the proven FP8-E4M3FN frozen-expert loader (`~23 GiB` VRAM) + FP32 dense weights +
gradient checkpointing + optional FP8 KV STE hooks, exporting a compact `~25 MB` BF16 LoRA
`overlay.safetensors` that merges cleanly into Inkling-2-Mini without touching `experts.stide`.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from ..config import TrainerConfig
from .grpo import (
    TrainSummary,
    chunked_token_logprobs,
    compute_group_advantages,
    dr_grpo_loss,
    render_chatml_prompt,
    render_completion_text,
)

# Maps kind name -> (layer attribute path relative to `model.layers[i]`, safetensors suffix after `model.llm.layers.{L}.`)
INKLING2_EXT_KINDS: dict[str, tuple[str, str]] = {
    "wq_du":            ("self_attn.q_proj.linear",                 "attn.wq_du.weight"),
    "wk_dv":            ("self_attn.k_proj.linear",                 "attn.wk_dv.weight"),
    "wv_dv":            ("self_attn.v_proj.linear",                 "attn.wv_dv.weight"),
    "wo_ud":            ("self_attn.o_proj.linear",                 "attn.wo_ud.weight"),
    "gate_attn":        ("self_attn.o_proj.gate_proj",              "attn.gate_attn.weight"),
    "wr_du":            ("self_attn.relative_position_bias.linear", "attn.wr_du.weight"),
    "attn_sink":        ("self_attn.sink_proj",                     "attn.attn_sink_proj.weight"),
    "ctrl_attn_gain":   ("q_message_gate.message_gate_proj",        "controllers.attn.gain_weight"),
    "ctrl_attn_forget": ("q_message_gate.forget_gate_proj",         "controllers.attn.forget_weight"),
    "ctrl_k_gain":      ("k_message_gate.message_gate_proj",        "controllers.k.gain_weight"),
    "ctrl_k_forget":    ("k_message_gate.forget_gate_proj",         "controllers.k.forget_weight"),
    "ctrl_v_gain":      ("v_message_gate.message_gate_proj",        "controllers.v.gain_weight"),
    "ctrl_v_forget":    ("v_message_gate.forget_gate_proj",         "controllers.v.forget_weight"),
    "ctrl_mlp_gain":    ("mlp_message_gate.message_gate_proj",      "controllers.mlp.gain_weight"),
    "ctrl_mlp_forget":  ("mlp_message_gate.forget_gate_proj",       "controllers.mlp.forget_weight"),
}


def parse_layer_spec(spec: str) -> list[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def _import_study_lm(study_dir: str) -> Any:
    candidates = [
        Path(study_dir) if study_dir else None,
        Path(r"c:\Users\raspb\git\smalltide\experiments\loop_study"),
    ]
    resolved = next((p for p in candidates if p is not None and (p / "lm.py").exists()), None)
    if resolved is None:
        raise FileNotFoundError(
            "Could not locate Inkling-2 study loader `lm.py`. Set `trainer.inkling2_study_dir` in your TOML config."
        )
    for p in (str(resolved), str(resolved / "tf_src" / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import lm  # type: ignore
    return lm


def _attach_loras(lm_mod: Any, model: Any, kinds: list[str], rank: int, alpha: float, layers: list[int]) -> dict[tuple[int, str], Any]:
    loras: dict[tuple[int, str], Any] = {}
    for layer_idx in layers:
        layer = model.layers[layer_idx]
        for kind in kinds:
            if kind not in INKLING2_EXT_KINDS:
                continue
            attr_path, _ = INKLING2_EXT_KINDS[kind]
            parts = attr_path.split(".")
            parent = layer
            ok = True
            for p in parts[:-1]:
                if not hasattr(parent, p):
                    ok = False
                    break
                parent = getattr(parent, p)
            if not ok or not hasattr(parent, parts[-1]):
                continue
            mod = getattr(parent, parts[-1])
            if mod is None or not hasattr(mod, "weight"):
                continue
            r_eff = min(rank, min(mod.weight.shape))
            lo = lm_mod.LoRA(mod, r_eff, alpha * (r_eff / rank))
            setattr(parent, parts[-1], lo)
            loras[(layer_idx, kind)] = lo
    return loras


def _load_warm_start_overlay(loras: dict[tuple[int, str], Any], overlay_path: Path) -> int:
    import torch
    from safetensors.torch import load_file

    if not overlay_path.exists():
        return 0
    tensors = load_file(str(overlay_path))
    loaded = 0
    for (layer_idx, kind), lo in loras.items():
        _, suffix = INKLING2_EXT_KINDS[kind]
        st_key = f"model.llm.layers.{layer_idx}.{suffix}"
        k_a = f"{st_key}.lora_A"
        k_b = f"{st_key}.lora_B"
        if k_a in tensors and k_b in tensors:
            a_t = tensors[k_a].to(device=lo.A.device, dtype=lo.A.dtype)
            # Export stores B pre-multiplied by lo.scale; unscale on reload so forward stays exact!
            b_t = (tensors[k_b].to(device=lo.B.device, dtype=lo.B.dtype)) / max(lo.scale, 1e-12)
            if a_t.shape == lo.A.shape and b_t.shape == lo.B.shape:
                with torch.no_grad():
                    lo.A.copy_(a_t)
                    lo.B.copy_(b_t)
                loaded += 1
    return loaded


def train_inkling2_grpo(
    cfg: TrainerConfig,
    rollout_groups: list[dict[str, Any]],
    out_overlay_path: Path,
    *,
    prev_overlay: Path | None = None,
) -> TrainSummary:
    """Runs Dr. GRPO on Inkling-2-Mini BF16 dense+controller LoRA and exports `overlay.safetensors`."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer

    t0 = time.time()
    lm = _import_study_lm(cfg.inkling2_study_dir)

    tok_path = cfg.tokenizer_path or str(Path(cfg.model_dir) / "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)

    # 1. Build variance-filtered training trajectories (token ids + prompt boundary + advantage)
    prepared: list[tuple[list[int], int, float, float]] = []  # (full_ids, prompt_len, adv, reward)
    used_groups = 0
    all_rewards: list[float] = []
    for grp in rollout_groups:
        samples = grp.get("samples") or []
        rewards = [float(s.get("reward", 0.0)) for s in samples]
        all_rewards.extend(rewards)
        advs = compute_group_advantages(rewards, min_std=cfg.min_reward_std)
        if advs is None:
            continue
        prompt_text = render_chatml_prompt(grp.get("messages") or [], grp.get("tools") or [])
        p_ids = tok.encode(prompt_text, add_special_tokens=False).ids
        if len(p_ids) < 2 or len(p_ids) >= cfg.max_seq_len - 8:
            continue
        group_added = 0
        for s, adv, rew in zip(samples, advs, rewards):
            if abs(adv) < 1e-6:
                continue
            comp_text = render_completion_text(s)
            c_ids = tok.encode(comp_text, add_special_tokens=False).ids
            if not c_ids:
                continue
            full_ids = (p_ids + c_ids)[: cfg.max_seq_len]
            if len(full_ids) <= len(p_ids) + 1:
                continue
            prepared.append((full_ids, len(p_ids), adv, rew))
            group_added += 1
        if group_added > 0:
            used_groups += 1

    if not prepared:
        raise RuntimeError(
            f"No variance-bearing rollout groups available for GRPO (total_groups={len(rollout_groups)}, min_std={cfg.min_reward_std})."
        )

    print(
        f"[tsuki-train:inkling2] Prepared {len(prepared)} samples across {used_groups}/{len(rollout_groups)} groups",
        flush=True,
    )

    # 2. Load Inkling-2-Mini (FP8 frozen experts ~23 GiB + FP32 dense) & attach LoRAs
    model, unembed, mcfg = lm.load_model(cfg.model_dir, device=cfg.device, verbose=True, fp8_experts=cfg.fp8_experts)
    layers = parse_layer_spec(cfg.layers)
    loras = _attach_loras(lm, model, cfg.kinds, cfg.rank, cfg.alpha, layers)
    if prev_overlay is not None and cfg.warm_start:
        n_loaded = _load_warm_start_overlay(loras, prev_overlay)
        print(f"[tsuki-train:inkling2] Warm-started {n_loaded}/{len(loras)} LoRA modules from {prev_overlay}", flush=True)

    fp8_kv_state = lm.add_fp8_kv_hooks(model) if cfg.fp8_kv_prob > 0.0 else None
    params = [p for lo in loras.values() for p in (lo.A, lo.B)]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def _seq_logprobs(ids: list[int], prompt_len: int) -> torch.Tensor:
        h = lm.hidden(model, ids)
        # Predict token at index `t` from hidden state `t - 1`, for `t in [prompt_len .. len(ids)-1]`
        pos = torch.arange(prompt_len - 1, len(ids) - 1, device=h.device, dtype=torch.long)
        tgt = torch.tensor(ids[prompt_len:], device=h.device, dtype=torch.long)
        return chunked_token_logprobs(
            lambda ps: lm.logits_at(h, unembed, mcfg, ps),
            tgt,
            positions=pos,
            chunk_size=128,
        )

    # 3. Precompute immutable base `ref_lp` and pre-update `old_lp` (no grad, zero extra VRAM)
    ref_lps: list[torch.Tensor] = []
    old_lps: list[torch.Tensor] = []
    with torch.no_grad():
        lm.set_fp8_kv(fp8_kv_state, False)
        lm.set_lora(loras, False)
        for full_ids, p_len, _, _ in prepared:
            ref_lps.append(_seq_logprobs(full_ids, p_len).detach().cpu())
        lm.set_lora(loras, True)
        for full_ids, p_len, _, _ in prepared:
            old_lps.append(_seq_logprobs(full_ids, p_len).detach().cpu())

    # 4. Clipped Dr. GRPO epochs
    total_micro = cfg.grpo_epochs * len(prepared)
    total_opt_steps = min(cfg.max_steps, max(1, math.ceil(total_micro / max(1, cfg.grad_accum))))
    opt_steps = 0
    pg_losses: list[float] = []
    kls: list[float] = []
    clips: list[float] = []

    opt.zero_grad(set_to_none=True)
    micro_in_accum = 0
    rng = random.Random(42)

    for epoch in range(cfg.grpo_epochs):
        order = list(range(len(prepared)))
        rng.shuffle(order)
        for idx in order:
            if opt_steps >= cfg.max_steps:
                break
            full_ids, p_len, adv, _ = prepared[idx]
            use_fp8_kv = cfg.fp8_kv_prob > 0.0 and rng.random() < cfg.fp8_kv_prob
            lm.set_fp8_kv(fp8_kv_state, use_fp8_kv)
            lm.set_lora(loras, True)

            new_lp = _seq_logprobs(full_ids, p_len)
            old_lp = old_lps[idx].to(new_lp.device)
            ref_lp = ref_lps[idx].to(new_lp.device)
            loss, pg_v, kl_v, clip_v = dr_grpo_loss(
                new_lp,
                old_lp,
                ref_lp,
                adv,
                clip_low=cfg.clip_low,
                clip_high=cfg.clip_high,
                kl_beta=cfg.kl_beta,
            )
            (loss / max(1, cfg.grad_accum)).backward()
            pg_losses.append(pg_v)
            kls.append(kl_v)
            clips.append(clip_v)
            micro_in_accum += 1

            if micro_in_accum >= cfg.grad_accum:
                # Cosine LR decay
                progress = opt_steps / max(1, total_opt_steps)
                lr_now = cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
                for g in opt.param_groups:
                    g["lr"] = max(lr_now, cfg.lr * 0.1)
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                micro_in_accum = 0
                if opt_steps % 5 == 0 or opt_steps == total_opt_steps:
                    print(
                        f"[tsuki-train:inkling2] step={opt_steps}/{total_opt_steps} "
                        f"pg={sum(pg_losses[-5:]) / len(pg_losses[-5:]):.4f} "
                        f"kl={sum(kls[-5:]) / len(kls[-5:]):.4f} "
                        f"clip={sum(clips[-5:]) / len(clips[-5:]):.2%}",
                        flush=True,
                    )

    if micro_in_accum > 0 and opt_steps < cfg.max_steps:
        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        opt.step()
        opt.zero_grad(set_to_none=True)
        opt_steps += 1

    # 5. Enforce ||delta|| / ||W|| safety bound and export compact BF16 overlay.safetensors
    adapter_tensors: dict[str, torch.Tensor] = {}
    max_ratio = 0.0
    with torch.no_grad():
        for (layer_idx, kind), lo in sorted(loras.items()):
            delta = lo.delta().float()
            w_norm = float(lo.weight.float().norm().item())
            d_norm = float(delta.norm().item())
            ratio = d_norm / max(w_norm, 1e-12)
            scale_clamp = 1.0
            if cfg.max_delta_ratio > 0 and ratio > cfg.max_delta_ratio:
                scale_clamp = cfg.max_delta_ratio / ratio
                ratio = cfg.max_delta_ratio
            if ratio > max_ratio:
                max_ratio = ratio
            _, suffix = INKLING2_EXT_KINDS[kind]
            st_key = f"model.llm.layers.{layer_idx}.{suffix}"
            adapter_tensors[f"{st_key}.lora_A"] = lo.A.detach().to(torch.bfloat16).cpu().contiguous()
            adapter_tensors[f"{st_key}.lora_B"] = (
                (lo.B.detach().float() * (lo.scale * scale_clamp)).to(torch.bfloat16).cpu().contiguous()
            )

    out_overlay_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        adapter_tensors,
        str(out_overlay_path),
        metadata={
            "format": "tsuki_inkling2_bf16_lora_v1",
            "base_model": str(cfg.model_dir),
            "rank": str(cfg.rank),
            "alpha": str(cfg.alpha),
            "layers": cfg.layers,
            "mean_kl": f"{sum(kls) / max(1, len(kls)):.6f}",
            "max_delta_ratio": f"{max_ratio:.6f}",
        },
    )
    elapsed = time.time() - t0
    print(
        f"[tsuki-train:inkling2] Exported overlay -> {out_overlay_path} "
        f"({out_overlay_path.stat().st_size / 1e6:.1f} MB, max|dW|/|W|={max_ratio:.4f}, {elapsed:.1f}s)",
        flush=True,
    )
    return TrainSummary(
        backend="inkling2",
        overlay_path=str(out_overlay_path),
        total_groups=len(rollout_groups),
        used_groups=used_groups,
        used_samples=len(prepared),
        optimizer_steps=opt_steps,
        mean_reward=sum(all_rewards) / max(1, len(all_rewards)),
        mean_pg_loss=sum(pg_losses) / max(1, len(pg_losses)),
        mean_kl=sum(kls) / max(1, len(kls)),
        clip_frac=sum(clips) / max(1, len(clips)),
        max_delta_ratio=max_ratio,
        elapsed_secs=round(elapsed, 2),
    )
