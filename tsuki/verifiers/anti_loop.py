"""Anti-loop penalty verifier (verbatim line/paragraph loops + thinking spirals)."""

from __future__ import annotations

import re
from typing import Any

from .base import RewardResult, completion_full_text

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。\n])\s+")


def detect_loop_details(text: str) -> tuple[bool, str]:
    """Detects exact verbatim repeats and paraphrased circular thinking spirals."""
    if len(text) < 200:
        return False, ""

    # 1. Exact repeated lines (>= 36 chars repeated >= 4 times)
    line_counts: dict[str, int] = {}
    for raw in text.splitlines():
        s = raw.strip()
        if len(s) >= 36:
            c = line_counts.get(s, 0) + 1
            if c >= 4:
                return True, f"exact_line_repeat(x{c})"
            line_counts[s] = c

    # 2. Trailing window repeat (80-char slice appearing >= 4 times in last 4096 chars)
    tail = text[-4096:]
    if len(tail) >= 320:
        needle = tail[-100:-20]
        if len(needle.strip()) >= 36 and tail.count(needle) >= 4:
            return True, "tail_window_repeat"

    # 3. Paraphrased sentence spiral: high Jaccard overlap among recent sentences
    sents = [s.strip().lower() for s in _SENTENCE_SPLIT.split(text[-3000:]) if len(s.strip()) >= 30]
    if len(sents) >= 8:
        recent = sents[-10:]
        tok_sets = [set(re.findall(r"[a-z0-9_]+", s)) for s in recent]
        high_sim = 0
        for i in range(len(tok_sets)):
            if len(tok_sets[i]) < 5:
                continue
            for j in range(i + 1, len(tok_sets)):
                if len(tok_sets[j]) < 5:
                    continue
                inter = len(tok_sets[i] & tok_sets[j])
                union = len(tok_sets[i] | tok_sets[j])
                if union > 0 and (inter / union) >= 0.78:
                    high_sim += 1
        if high_sim >= 6:
            return True, f"thinking_spiral(pairs={high_sim})"

    return False, ""


class AntiLoopVerifier:
    """Applies a strong penalty whenever a completion loops or stalls at max_tokens."""

    name = "anti_loop"

    def __init__(self, loop_penalty: float = -0.5, length_penalty: float = -0.15) -> None:
        self.loop_penalty = loop_penalty
        self.length_penalty = length_penalty

    def score(self, task: dict[str, Any], completion: dict[str, Any]) -> RewardResult:
        full = completion_full_text(completion)
        is_loop, reason = detect_loop_details(full)
        hit_len = completion.get("finish_reason") == "length"
        if is_loop:
            return RewardResult(
                score=self.loop_penalty,
                passed=False,
                breakdown={"anti_loop": self.loop_penalty},
                reason=reason,
            )
        if hit_len:
            return RewardResult(
                score=self.length_penalty,
                passed=False,
                breakdown={"anti_loop": self.length_penalty},
                reason="hit_max_tokens",
            )
        return RewardResult(score=0.0, passed=True, breakdown={"anti_loop": 0.0}, reason="clean")
