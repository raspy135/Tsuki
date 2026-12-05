"""Verifier registry and unified task-scoring helper."""

from __future__ import annotations

from typing import Any

from .anti_loop import AntiLoopVerifier
from .base import RewardResult, RewardVerifier
from .code_sandbox import CodeSandboxVerifier
from .tool_schema import ToolSchemaVerifier

_CODE = CodeSandboxVerifier()
_TOOL = ToolSchemaVerifier()
_LOOP = AntiLoopVerifier()


def score_completion(task: dict[str, Any], completion: dict[str, Any]) -> RewardResult:
    """Scores a rollout using the task's primary verifier + always-on anti-loop modifier."""
    vtype = str(task.get("verifier") or "code_sandbox").lower()
    if vtype == "code_sandbox":
        primary = _CODE.score(task, completion)
    elif vtype == "tool_schema":
        primary = _TOOL.score(task, completion)
    elif vtype == "anti_loop":
        primary = RewardResult(score=1.0, passed=True, breakdown={"base": 1.0}, reason="anti_loop_only")
    else:
        primary = RewardResult(score=0.0, passed=False, breakdown={}, reason=f"unknown_verifier:{vtype}")

    loop_res = _LOOP.score(task, completion)
    breakdown = {**primary.breakdown, **loop_res.breakdown}
    total = round(primary.score + loop_res.score, 4)
    passed = primary.passed and loop_res.passed
    reason = primary.reason if loop_res.passed else f"{primary.reason}+{loop_res.reason}"
    return RewardResult(score=total, passed=passed, breakdown=breakdown, reason=reason)


__all__ = [
    "AntiLoopVerifier",
    "CodeSandboxVerifier",
    "RewardResult",
    "RewardVerifier",
    "ToolSchemaVerifier",
    "score_completion",
]
