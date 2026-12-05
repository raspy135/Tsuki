"""Concurrent OpenAI-compatible rollout collector & server lifecycle helper.

Works identically with SmallTide, vLLM, SGLang, llama-server (llama.cpp), Ollama, and Strata.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import RolloutConfig
from ..verifiers import score_completion


@dataclass
class RolloutSample:
    idx: int
    content: str
    reasoning_content: str
    tool_calls: list[Any]
    finish_reason: str
    reward: float
    passed: bool
    reason: str
    breakdown: dict[str, float] = field(default_factory=dict)
    completion_tokens: int = 0
    elapsed_ms: float = 0.0


@dataclass
class RolloutGroup:
    task_id: str
    verifier: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    samples: list[RolloutSample]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "verifier": self.verifier,
            "messages": self.messages,
            "tools": self.tools,
            "samples": [asdict(s) for s in self.samples],
        }


def load_tasks(paths: list[str | Path], limit: int = 0) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for p in paths:
        fp = Path(p)
        if not fp.exists():
            continue
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj, dict):
                    tasks.append(obj)
    if limit > 0 and len(tasks) > limit:
        tasks = tasks[:limit]
    return tasks


def _single_chat_call(cfg: RolloutConfig, task: dict[str, Any], seed: int) -> tuple[dict[str, Any], float]:
    url = cfg.base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": task["messages"],
        "max_tokens": int(task.get("max_tokens") or cfg.max_tokens),
        "temperature": float(task.get("temperature") if task.get("temperature") is not None else cfg.temperature),
        "top_p": cfg.top_p,
        "stream": False,
        "seed": seed,
    }
    if task.get("tools"):
        payload["tools"] = task["tools"]
    if cfg.enable_thinking is not None:
        payload["enable_thinking"] = cfg.enable_thinking

    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    t0 = time.perf_counter()
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=cfg.timeout_secs) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    ms = (time.perf_counter() - t0) * 1000.0
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    return (
        {
            "content": msg.get("content") or "",
            "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": str(choice.get("finish_reason") or "stop"),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
        },
        ms,
    )


def collect_rollouts(
    cfg: RolloutConfig,
    tasks: list[dict[str, Any]],
    *,
    group_size: int | None = None,
    out_jsonl: str | Path | None = None,
    base_seed: int = 1000,
) -> list[RolloutGroup]:
    """Generates `G` rollouts per task concurrently and scores every completion with RLVR verifiers."""
    G = max(1, int(group_size or cfg.group_size))
    jobs: list[tuple[int, int, dict[str, Any], int]] = []
    for ti, task in enumerate(tasks):
        for gi in range(G):
            jobs.append((ti, gi, task, base_seed + ti * 100 + gi))

    raw_results: dict[tuple[int, int], RolloutSample] = {}

    def _run(job: tuple[int, int, dict[str, Any], int]) -> tuple[int, int, RolloutSample]:
        ti, gi, task, seed = job
        try:
            comp, ms = _single_chat_call(cfg, task, seed)
            res = score_completion(task, comp)
            sample = RolloutSample(
                idx=gi,
                content=comp["content"],
                reasoning_content=comp["reasoning_content"],
                tool_calls=comp["tool_calls"],
                finish_reason=comp["finish_reason"],
                reward=res.score,
                passed=res.passed,
                reason=res.reason,
                breakdown=res.breakdown,
                completion_tokens=comp["completion_tokens"],
                elapsed_ms=round(ms, 1),
            )
        except Exception as exc:
            sample = RolloutSample(
                idx=gi,
                content="",
                reasoning_content="",
                tool_calls=[],
                finish_reason="error",
                reward=-1.0,
                passed=False,
                reason=f"rollout_err:{exc}",
            )
        return ti, gi, sample

    t0 = time.perf_counter()
    done = 0
    total = len(jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as pool:
        for ti, gi, sample in pool.map(_run, jobs):
            raw_results[(ti, gi)] = sample
            done += 1
            if done % max(1, G) == 0 or done == total:
                elapsed = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"[tsuki-rollout] {done}/{total} completions ({elapsed:.1f}s)",
                    flush=True,
                )

    groups: list[RolloutGroup] = []
    for ti, task in enumerate(tasks):
        samples = [raw_results[(ti, gi)] for gi in range(G)]
        groups.append(
            RolloutGroup(
                task_id=str(task.get("id") or f"task_{ti:04d}"),
                verifier=str(task.get("verifier") or "code_sandbox"),
                messages=list(task["messages"]),
                tools=list(task.get("tools") or []),
                samples=samples,
            )
        )

    if out_jsonl is not None:
        out_p = Path(out_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            for g in groups:
                f.write(json.dumps(g.to_dict(), ensure_ascii=False) + "\n")

    return groups


class ServerLifecycle:
    """Optional start/stop controller so Tsuki can free VRAM before PyTorch training and restart for eval."""

    def __init__(self, cfg: RolloutConfig) -> None:
        self.cfg = cfg
        self._proc: subprocess.Popen[str] | None = None

    def is_healthy(self) -> bool:
        url = self.cfg.base_url.rstrip("/") + self.cfg.health_path
        try:
            with urllib.request.urlopen(url, timeout=3.0) as r:
                return 200 <= r.status < 300
        except Exception:
            return False

    def wait_healthy(self) -> bool:
        deadline = time.time() + self.cfg.startup_timeout_secs
        while time.time() < deadline:
            if self.is_healthy():
                return True
            time.sleep(1.5)
        return False

    def start(self, extra_env: dict[str, str | None] | None = None) -> None:
        if not self.cfg.start_cmd:
            return
        env = os.environ.copy()
        if extra_env:
            for k, v in extra_env.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v

        cwd = str(Path(self.cfg.start_cwd).resolve()) if self.cfg.start_cwd else None
        log_fp = None
        if self.cfg.server_log:
            log_path = Path(self.cfg.server_log)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_fp = log_path.open("a", encoding="utf-8")
            log_fp.write(f"\n--- [tsuki-server] start {time.strftime('%Y-%m-%d %H:%M:%S')} cmd={self.cfg.start_cmd} ---\n")
            log_fp.flush()

        popen_kwargs: dict[str, Any] = {
            "shell": True,
            "env": env,
            "cwd": cwd,
            "stdin": subprocess.DEVNULL,
            "stdout": log_fp if log_fp is not None else subprocess.DEVNULL,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
            )
        else:
            popen_kwargs["start_new_session"] = True

        print(f"[tsuki-server] starting: {self.cfg.start_cmd} (cwd={cwd or '.'})", flush=True)
        try:
            self._proc = subprocess.Popen(self.cfg.start_cmd, **popen_kwargs)
        finally:
            if log_fp is not None:
                log_fp.close()

        if not self.wait_healthy():
            raise RuntimeError(
                f"Inference server failed health check within {self.cfg.startup_timeout_secs}s"
            )

    def stop(self) -> None:
        if self.cfg.stop_cmd:
            print(f"[tsuki-server] stopping: {self.cfg.stop_cmd}", flush=True)
            subprocess.run(self.cfg.stop_cmd, shell=True, check=False)
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

        # Wait for the HTTP port to actually go down, then give the GPU driver time to free VRAM.
        deadline = time.time() + 15.0
        while time.time() < deadline and self.is_healthy():
            time.sleep(0.5)
        time.sleep(2.5)
