"""RLVR Verifier protocol and composite reward combiner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class RewardResult:
    score: float
    passed: bool
    breakdown: dict[str, float] = field(default_factory=dict)
    reason: str = ""


class RewardVerifier(Protocol):
    name: str

    def score(self, task: dict[str, Any], completion: dict[str, Any]) -> RewardResult: ...


def completion_full_text(completion: dict[str, Any]) -> str:
    """Concatenates reasoning + content for loop / format checks."""
    rc = str(completion.get("reasoning_content") or "")
    ct = str(completion.get("content") or "")
    if rc and ct:
        return f"{rc}\n{ct}"
    return ct or rc
