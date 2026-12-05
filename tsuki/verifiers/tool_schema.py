"""Tool-call JSON / XML schema verifier for agentic RLVR."""

from __future__ import annotations

import json
import re
from typing import Any

from .base import RewardResult

_XML_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_XML_FN_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL | re.IGNORECASE)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL | re.IGNORECASE)


def _check_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    return True


def extract_tool_calls(completion: dict[str, Any]) -> list[tuple[str, dict[str, Any] | None]]:
    """Extracts `(name, parsed_args_or_None)` from OpenAI `tool_calls` or inline XML `<tool_call>`."""
    out: list[tuple[str, dict[str, Any] | None]] = []
    tcs = completion.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                out.append((name, raw_args))
            elif isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    out.append((name, parsed if isinstance(parsed, dict) else None))
                except Exception:
                    out.append((name, None))
            else:
                out.append((name, None))
        return out

    content = str(completion.get("content") or "")
    for blk in _XML_CALL_RE.findall(content):
        blk_s = blk.strip()
        if blk_s.startswith("{"):
            try:
                obj = json.loads(blk_s)
                if isinstance(obj, dict) and obj.get("name"):
                    args = obj.get("arguments")
                    out.append((str(obj["name"]), args if isinstance(args, dict) else None))
                    continue
            except Exception:
                out.append(("", None))
                continue
        m_fn = _XML_FN_RE.search(blk_s)
        if m_fn:
            fname = m_fn.group(1).strip()
            body = m_fn.group(2)
            params: dict[str, Any] = {}
            for pk, pv in _XML_PARAM_RE.findall(body):
                pvs = pv.strip()
                try:
                    params[pk.strip()] = json.loads(pvs)
                except Exception:
                    params[pk.strip()] = pvs
            out.append((fname, params))
    return out


class ToolSchemaVerifier:
    """Verifies tool-call syntax, allowed tool name, required parameters, types, and expected args."""

    name = "tool_schema"

    def score(self, task: dict[str, Any], completion: dict[str, Any]) -> RewardResult:
        tools = task.get("tools") or []
        schemas: dict[str, dict[str, Any]] = {}
        for t in tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            name = str(fn.get("name") or "")
            if name:
                schemas[name] = fn.get("parameters") or {}

        expected_tool = task.get("expected_tool")
        expected_args = task.get("expected_args") or {}
        calls = extract_tool_calls(completion)

        if not calls:
            if expected_tool is None and not task.get("require_tool_call", True):
                return RewardResult(score=1.0, passed=True, breakdown={"tool": 1.0}, reason="no_tool_needed")
            return RewardResult(score=0.0, passed=False, breakdown={"tool": 0.0}, reason="missing_tool_call")

        # Score the first matching (or first) tool call
        best = calls[0]
        if expected_tool:
            for c in calls:
                if c[0] == expected_tool:
                    best = c
                    break
        name, args = best

        if not name or (schemas and name not in schemas):
            return RewardResult(score=0.1, passed=False, breakdown={"tool": 0.1}, reason=f"unknown_tool:{name}")
        if args is None:
            return RewardResult(score=0.2, passed=False, breakdown={"tool": 0.2}, reason="invalid_json_args")

        pts = 0.35
        schema = schemas.get(name) or {}
        required = schema.get("required") or []
        props = schema.get("properties") or {}

        missing_req = [r for r in required if r not in args]
        if missing_req:
            return RewardResult(
                score=pts,
                passed=False,
                breakdown={"tool": pts},
                reason=f"missing_required:{','.join(missing_req)}",
            )
        pts += 0.25

        bad_types = []
        for k, v in args.items():
            if k in props and isinstance(props[k], dict) and "type" in props[k]:
                if not _check_json_type(v, str(props[k]["type"])):
                    bad_types.append(k)
        if bad_types:
            return RewardResult(
                score=pts,
                passed=False,
                breakdown={"tool": pts},
                reason=f"bad_type:{','.join(bad_types)}",
            )
        pts += 0.15

        if expected_tool and name != expected_tool:
            return RewardResult(
                score=pts * 0.5,
                passed=False,
                breakdown={"tool": pts * 0.5},
                reason=f"wrong_tool:{name}!={expected_tool}",
            )

        if expected_args:
            matched = 0
            for ek, ev in expected_args.items():
                got = args.get(ek)
                if got == ev or (isinstance(ev, str) and isinstance(got, str) and ev.lower() in got.lower()):
                    matched += 1
            frac = matched / len(expected_args)
            total = round(pts + 0.25 * frac, 4)
            ok = matched == len(expected_args)
            return RewardResult(
                score=1.0 if ok else total,
                passed=ok,
                breakdown={"tool": 1.0 if ok else total},
                reason="ok" if ok else f"args_matched:{matched}/{len(expected_args)}",
            )

        return RewardResult(score=1.0, passed=True, breakdown={"tool": 1.0}, reason="schema_valid")
