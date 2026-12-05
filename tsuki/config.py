"""Typed TOML configuration for Tsuki overnight RL runs."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RolloutConfig:
    base_url: str = "http://127.0.0.1:8001"
    model: str = "inkling-2-mini"
    api_key: str = "tsuki-trainer"
    group_size: int = 8
    concurrency: int = 4
    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int = 1024
    timeout_secs: float = 180.0
    health_path: str = "/health"
    start_cmd: str = ""
    start_cwd: str = ""
    stop_cmd: str = ""
    server_log: str = "data/smalltide_sleep.log"
    startup_timeout_secs: float = 120.0
    enable_thinking: bool | None = None


@dataclass
class DreamsConfig:
    enabled: bool = True
    waking_log_dir: str = "data/waking_logs"
    users: list[str] = field(default_factory=list)
    max_dream_tasks: int = 32
    include_retries: bool = True
    include_aborts: bool = True
    include_loops: bool = True
    include_tool_errors: bool = True


@dataclass
class TrainerConfig:
    backend: str = "inkling2"  # "inkling2" | "hf_peft"
    model_dir: str = ""
    tokenizer_path: str = ""
    # Optional path to SmallTide's loop_study folder / custom transformers checkout for Inkling-2
    inkling2_study_dir: str = ""
    fp8_experts: bool = True
    fp8_kv_prob: float = 0.5
    layers: str = "6-23"
    kinds: list[str] = field(default_factory=lambda: [
        "wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn", "wr_du", "attn_sink",
        "ctrl_attn_gain", "ctrl_attn_forget", "ctrl_mlp_gain", "ctrl_mlp_forget",
    ])
    # Standard HF PEFT target modules (used when backend == "hf_peft")
    peft_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ])
    load_in_4bit: bool = False
    rank: int = 16
    alpha: float = 32.0
    lr: float = 2e-5
    weight_decay: float = 0.01
    grpo_epochs: int = 2
    max_steps: int = 60
    grad_accum: int = 4
    clip_low: float = 0.2
    clip_high: float = 0.28
    kl_beta: float = 0.06
    max_grad_norm: float = 1.0
    max_seq_len: int = 4096
    min_reward_std: float = 0.02
    max_delta_ratio: float = 0.03
    warm_start: bool = True
    device: str = "cuda"


@dataclass
class OverlayConfig:
    dir: str = "overlays"
    export_gguf_script: str = ""  # Optional path to llama.cpp/convert_lora_to_gguf.py
    bake_dir: str = ""            # Optional merged checkpoint dir (for engines without runtime overlay)


@dataclass
class GateConfig:
    eval_tasks: str = "tasks/eval_gate.jsonl"
    min_pass_delta: float = 0.0        # Must improve (or match >= 0.0 with higher reward) to promote
    min_reward_delta: float = 0.005    # Required mean reward gain when pass rate ties
    max_loop_rate: float = 0.02        # Hard safety ceiling on loop rate
    max_mean_kl: float = 0.08          # Hard ceiling on trainer-reported mean KL vs base
    reports_dir: str = "reports"


@dataclass
class TsukiConfig:
    tasks_files: list[str] = field(default_factory=lambda: ["tasks/seed_coding_tool.jsonl"])
    max_tasks_per_night: int = 64
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    dreams: DreamsConfig = field(default_factory=DreamsConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    gate: GateConfig = field(default_factory=GateConfig)


def _merge_dc(dc_cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return dc_cls()
    valid = {f for f in dc_cls.__dataclass_fields__}
    filtered = {k: v for k, v in raw.items() if k in valid}
    return dc_cls(**filtered)


def load_config(path: str | Path) -> TsukiConfig:
    p = Path(path)
    with p.open("rb") as f:
        data = tomllib.load(f)
    top = data.get("tsuki") or {}
    return TsukiConfig(
        tasks_files=list(top.get("tasks_files", ["tasks/seed_coding_tool.jsonl"])),
        max_tasks_per_night=int(top.get("max_tasks_per_night", 64)),
        rollout=_merge_dc(RolloutConfig, data.get("rollout")),
        dreams=_merge_dc(DreamsConfig, data.get("dreams")),
        trainer=_merge_dc(TrainerConfig, data.get("trainer")),
        overlay=_merge_dc(OverlayConfig, data.get("overlay")),
        gate=_merge_dc(GateConfig, data.get("gate")),
    )
