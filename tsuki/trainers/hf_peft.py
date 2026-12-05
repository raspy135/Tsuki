"""Engine-agnostic Hugging Face + PEFT LoRA GRPO trainer for vLLM, SGLang, llama.cpp, and Ollama."""

from __future__ import annotations

import math
import random
import subprocess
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


def train_hf_peft_grpo(
    cfg: TrainerConfig,
    rollout_groups: list[dict[str, Any]],
    out_adapter_dir: Path,
    *,
    prev_adapter_dir: Path | None = None,
    export_gguf_script: str = "",
) -> TrainSummary:
    """Runs Dr. GRPO on any Hugging Face causal LM with PEFT LoRA and exports standard PEFT (+ optional GGUF LoRA)."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_dir)

    def _encode_prompt(msgs: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[int]:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": True}
                if tools:
                    kwargs["tools"] = tools
                ids = tokenizer.apply_chat_template(msgs, **kwargs)
                return list(ids)
            except Exception:
                pass
        return list(tokenizer.encode(render_chatml_prompt(msgs, tools), add_special_tokens=False))

    prepared: list[tuple[list[int], int, float, float]] = []
    used_groups = 0
    all_rewards: list[float] = []
    for grp in rollout_groups:
        samples = grp.get("samples") or []
        rewards = [float(s.get("reward", 0.0)) for s in samples]
        all_rewards.extend(rewards)
        advs = compute_group_advantages(rewards, min_std=cfg.min_reward_std)
        if advs is None:
            continue
        p_ids = _encode_prompt(grp.get("messages") or [], grp.get("tools") or [])
        if len(p_ids) < 2 or len(p_ids) >= cfg.max_seq_len - 8:
            continue
        added = 0
        for s, adv, rew in zip(samples, advs, rewards):
            if abs(adv) < 1e-6:
                continue
            c_ids = list(tokenizer.encode(render_completion_text(s), add_special_tokens=False))
            if not c_ids:
                continue
            full_ids = (p_ids + c_ids)[: cfg.max_seq_len]
            if len(full_ids) <= len(p_ids) + 1:
                continue
            prepared.append((full_ids, len(p_ids), adv, rew))
            added += 1
        if added > 0:
            used_groups += 1

    if not prepared:
        raise RuntimeError(
            f"No variance-bearing rollout groups for HF PEFT GRPO (total={len(rollout_groups)}, min_std={cfg.min_reward_std})."
        )

    load_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if cfg.load_in_4bit:
        load_kwargs["load_in_4bit"] = True
    base_model = AutoModelForCausalLM.from_pretrained(cfg.model_dir, **load_kwargs)
    base_model.gradient_checkpointing_enable()

    if prev_adapter_dir is not None and cfg.warm_start and prev_adapter_dir.exists():
        model = PeftModel.from_pretrained(base_model, str(prev_adapter_dir), is_trainable=True)
        print(f"[tsuki-train:hf_peft] Warm-started PEFT adapter from {prev_adapter_dir}", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=cfg.rank,
            lora_alpha=cfg.alpha,
            target_modules=cfg.peft_target_modules,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
    model.train()

    dev = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def _seq_logprobs(ids: list[int], prompt_len: int) -> torch.Tensor:
        inp = torch.tensor([ids], device=dev, dtype=torch.long)
        logits_all = model(input_ids=inp, use_cache=False).logits[0]
        pos = torch.arange(prompt_len - 1, len(ids) - 1, device=dev, dtype=torch.long)
        tgt = torch.tensor(ids[prompt_len:], device=dev, dtype=torch.long)
        return chunked_token_logprobs(lambda ps: logits_all[ps], tgt, positions=pos, chunk_size=128)

    ref_lps: list[torch.Tensor] = []
    old_lps: list[torch.Tensor] = []
    with torch.no_grad():
        with model.disable_adapter():
            for full_ids, p_len, _, _ in prepared:
                ref_lps.append(_seq_logprobs(full_ids, p_len).detach().cpu())
        for full_ids, p_len, _, _ in prepared:
            old_lps.append(_seq_logprobs(full_ids, p_len).detach().cpu())

    total_micro = cfg.grpo_epochs * len(prepared)
    total_opt_steps = min(cfg.max_steps, max(1, math.ceil(total_micro / max(1, cfg.grad_accum))))
    opt_steps = 0
    pg_losses: list[float] = []
    kls: list[float] = []
    clips: list[float] = []
    opt.zero_grad(set_to_none=True)
    micro = 0
    rng = random.Random(42)

    for _epoch in range(cfg.grpo_epochs):
        order = list(range(len(prepared)))
        rng.shuffle(order)
        for idx in order:
            if opt_steps >= cfg.max_steps:
                break
            full_ids, p_len, adv, _ = prepared[idx]
            new_lp = _seq_logprobs(full_ids, p_len)
            loss, pg_v, kl_v, clip_v = dr_grpo_loss(
                new_lp,
                old_lps[idx].to(dev),
                ref_lps[idx].to(dev),
                adv,
                clip_low=cfg.clip_low,
                clip_high=cfg.clip_high,
                kl_beta=cfg.kl_beta,
            )
            (loss / max(1, cfg.grad_accum)).backward()
            pg_losses.append(pg_v)
            kls.append(kl_v)
            clips.append(clip_v)
            micro += 1
            if micro >= cfg.grad_accum:
                progress = opt_steps / max(1, total_opt_steps)
                lr_now = cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
                for g in opt.param_groups:
                    g["lr"] = max(lr_now, cfg.lr * 0.1)
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                micro = 0

    if micro > 0 and opt_steps < cfg.max_steps:
        torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
        opt.step()
        opt.zero_grad(set_to_none=True)
        opt_steps += 1

    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_adapter_dir))
    if export_gguf_script and Path(export_gguf_script).exists():
        gguf_out = out_adapter_dir / "adapter.gguf"
        subprocess.run(
            [sys.executable, export_gguf_script, "--base", cfg.model_dir, "--outfile", str(gguf_out), str(out_adapter_dir)],
            check=True,
        )
        print(f"[tsuki-train:hf_peft] Exported GGUF LoRA -> {gguf_out}", flush=True)

    elapsed = time.time() - t0
    return TrainSummary(
        backend="hf_peft",
        overlay_path=str(out_adapter_dir),
        total_groups=len(rollout_groups),
        used_groups=used_groups,
        used_samples=len(prepared),
        optimizer_steps=opt_steps,
        mean_reward=sum(all_rewards) / max(1, len(all_rewards)),
        mean_pg_loss=sum(pg_losses) / max(1, len(pg_losses)),
        mean_kl=sum(kls) / max(1, len(kls)),
        clip_frac=sum(clips) / max(1, len(clips)),
        max_delta_ratio=0.0,
        elapsed_secs=round(elapsed, 2),
    )
