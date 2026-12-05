"""Dream distiller: extracts high-signal verifiable RL tasks from daytime waking logs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..config import DreamsConfig


def _msg_chars(m: dict[str, Any]) -> int:
    c = m.get("content")
    return len(c) if isinstance(c, str) else len(json.dumps(c, ensure_ascii=False))


def _trim_messages(messages: list[dict[str, Any]], max_chars: int = 8000) -> list[dict[str, Any]]:
    """Keeps system prompt (truncated if huge) + most recent turns within `max_chars` for 4K GRPO."""
    if sum(_msg_chars(m) for m in messages) <= max_chars:
        return messages
    out: list[dict[str, Any]] = []
    budget = max_chars
    rest = list(messages)
    if rest and rest[0].get("role") == "system":
        sys_m = dict(rest.pop(0))
        c = sys_m.get("content")
        if isinstance(c, str) and len(c) > 2000:
            sys_m["content"] = c[:2000] + "\n...[truncated]"
        out.append(sys_m)
        budget -= _msg_chars(sys_m)
    tail: list[dict[str, Any]] = []
    for m in reversed(rest):
        mc = _msg_chars(m)
        if tail and budget - mc < 0:
            break
        if mc > max(budget, 1500):
            m = dict(m)
            c = m.get("content")
            if isinstance(c, str):
                m["content"] = "...[truncated]\n" + c[-max(budget, 1500):]
        tail.append(m)
        budget -= _msg_chars(m)
        if budget <= 0:
            break
    tail.reverse()
    return out + tail


def _msg_hash(messages: list[dict[str, Any]]) -> str:
    raw = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def distill_waking_logs(cfg: DreamsConfig) -> list[dict[str, Any]]:
    """Scans opted-in users' waking logs and extracts deduplicated high-signal dream tasks.

    Priority order:
      1. Tool-error recovery turns or malformed tool calls -> `tool_schema` verifier
      2. Loop suspects / max_tokens stalls / client aborts / retries -> `anti_loop` (+ `tool_schema` if tools present)
    """
    if not cfg.enabled:
        return []
    root = Path(cfg.waking_log_dir)
    if not root.exists():
        return []

    if cfg.users:
        files: list[Path] = []
        for u in cfg.users:
            udir = root / u
            if udir.exists():
                files.extend(sorted(udir.glob("*.jsonl"), reverse=True))
    else:
        files = sorted(root.rglob("*.jsonl"), reverse=True)

    seen: set[str] = set()
    dreams: list[dict[str, Any]] = []

    for fp in files:
        if len(dreams) >= cfg.max_dream_tasks:
            break
        with fp.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        for raw in reversed(lines):
            if len(dreams) >= cfg.max_dream_tasks:
                break
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            sig = rec.get("signals") or {}
            req = rec.get("request") or {}
            msgs = req.get("messages")
            if not isinstance(msgs, list) or not msgs:
                continue

            triggered = []
            if cfg.include_loops and (sig.get("has_loop_suspect") or sig.get("hit_max_tokens")):
                triggered.append("loop_or_len")
            if cfg.include_aborts and sig.get("client_aborted"):
                triggered.append("abort")
            if cfg.include_retries and sig.get("is_retry"):
                triggered.append("retry")
            if cfg.include_tool_errors and sig.get("tool_error_in_prompt"):
                triggered.append("tool_err")
            if not triggered:
                continue

            trimmed = _trim_messages(msgs, max_chars=8000)
            h = _msg_hash(trimmed)
            if h in seen:
                continue
            seen.add(h)

            tools = req.get("tools") if isinstance(req.get("tools"), list) else []
            verifier = "tool_schema" if tools else "anti_loop"
            dreams.append({
                "id": f"dream_{h[:10]}",
                "source": "waking_log",
                "dream_triggers": triggered,
                "user": rec.get("user") or fp.parent.name,
                "verifier": verifier,
                "require_tool_call": False,
                "messages": trimmed,
                "tools": tools,
                "max_tokens": min(int(req.get("max_tokens") or 1024), 1536),
            })

    return dreams
