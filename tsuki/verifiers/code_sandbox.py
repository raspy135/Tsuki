"""Sandboxed Python & Rust code verification (RLVR) with hard timeouts."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .base import RewardResult

_FENCE_RE = re.compile(r"```(?:python|py|rust|rs)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str, lang: str = "python") -> str:
    """Extracts the last matching fenced code block, falling back to raw text if no fences."""
    lang_re = re.compile(
        rf"```(?:{'python|py' if lang == 'python' else 'rust|rs'})\s*\n(.*?)```",
        re.DOTALL | re.IGNORECASE,
    )
    matches = lang_re.findall(text)
    if matches:
        return matches[-1].strip()
    generic = _FENCE_RE.findall(text)
    if generic:
        return generic[-1].strip()
    return text.strip()


def _minimal_env(*, for_rust: bool = False) -> dict[str, str]:
    keep = {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "PATHEXT",
        "COMSPEC",
        "HOME",
        "USERPROFILE",
    }
    if for_rust:
        keep.update({
            "ALLUSERSPROFILE",
            "PROGRAMDATA",
            "PROGRAMFILES",
            "PROGRAMFILES(X86)",
            "PROGRAMW6432",
            "COMMONPROGRAMFILES",
            "COMMONPROGRAMFILES(X86)",
            "COMMONPROGRAMW6432",
            "SYSTEMDRIVE",
            "LOCALAPPDATA",
            "APPDATA",
            "RUSTUP_HOME",
            "CARGO_HOME",
            "NUMBER_OF_PROCESSORS",
            "INCLUDE",
            "LIB",
            "VCINSTALLDIR",
        })
    return {k: v for k, v in os.environ.items() if k.upper() in keep}


class CodeSandboxVerifier:
    """Executes model-generated Python or Rust code against deterministic unit tests."""

    name = "code_sandbox"

    def __init__(self, timeout_secs: float = 12.0) -> None:
        self.timeout_secs = timeout_secs

    def score(self, task: dict[str, Any], completion: dict[str, Any]) -> RewardResult:
        lang = str(task.get("language") or "python").lower()
        tests = str(task.get("tests") or "").strip()
        content = str(completion.get("content") or "")
        code = extract_code(content, lang=lang)
        if not code:
            return RewardResult(score=0.0, passed=False, breakdown={"code": 0.0}, reason="empty_code")
        if lang == "python":
            return self._verify_python(code, tests)
        if lang == "rust":
            return self._verify_rust(code, tests)
        return RewardResult(score=0.0, passed=False, breakdown={"code": 0.0}, reason=f"unsupported_lang:{lang}")

    def _verify_python(self, code: str, tests: str) -> RewardResult:
        with tempfile.TemporaryDirectory(prefix="tsuki_py_") as td:
            sol_path = Path(td) / "solution.py"
            sol_path.write_text(code + "\n", encoding="utf-8")

            # 1. Syntax / compile check (+0.2 partial credit)
            try:
                compile(code, "solution.py", "exec")
            except SyntaxError as exc:
                return RewardResult(
                    score=0.0,
                    passed=False,
                    breakdown={"compile": 0.0, "tests": 0.0},
                    reason=f"syntax_error:{exc.msg}",
                )

            if not tests:
                return RewardResult(score=1.0, passed=True, breakdown={"compile": 0.2, "tests": 0.8}, reason="compiled")

            runner = (
                "import sys, traceback\n"
                "sys.path.insert(0, '.')\n"
                "from solution import *\n"
                f"{tests}\n"
                "print('__TSUKI_PASS__')\n"
            )
            test_path = Path(td) / "run_tests.py"
            test_path.write_text(runner, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(test_path)],
                    cwd=td,
                    env=_minimal_env(),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_secs,
                )
            except subprocess.TimeoutExpired:
                return RewardResult(
                    score=0.1,
                    passed=False,
                    breakdown={"compile": 0.2, "tests": -0.1},
                    reason="timeout",
                )

            if proc.returncode == 0 and "__TSUKI_PASS__" in proc.stdout:
                return RewardResult(
                    score=1.0,
                    passed=True,
                    breakdown={"compile": 0.2, "tests": 0.8},
                    reason="all_tests_passed",
                )
            err = (proc.stderr or proc.stdout).strip().splitlines()
            tail = err[-1][:120] if err else f"rc={proc.returncode}"
            return RewardResult(
                score=0.2,
                passed=False,
                breakdown={"compile": 0.2, "tests": 0.0},
                reason=f"test_failed:{tail}",
            )

    def _verify_rust(self, code: str, tests: str) -> RewardResult:
        with tempfile.TemporaryDirectory(prefix="tsuki_rs_") as td:
            src = Path(td) / "main.rs"
            exe = Path(td) / ("test_bin.exe" if os.name == "nt" else "test_bin")
            full_src = f"{code}\n\n{tests}\n"
            src.write_text(full_src, encoding="utf-8")
            try:
                comp = subprocess.run(
                    ["rustc", "--test", str(src), "-o", str(exe)],
                    cwd=td,
                    env=_minimal_env(for_rust=True),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_secs * 2,
                )
            except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
                return RewardResult(score=0.0, passed=False, breakdown={"compile": 0.0}, reason=f"rustc:{exc}")

            if comp.returncode != 0:
                err_lines = [ln.strip() for ln in (comp.stderr or comp.stdout).splitlines() if ln.strip()]
                head = err_lines[0][:120] if err_lines else f"rc={comp.returncode}"
                return RewardResult(score=0.0, passed=False, breakdown={"compile": 0.0, "tests": 0.0}, reason=f"compile_failed:{head}")

            try:
                run = subprocess.run(
                    [str(exe)],
                    cwd=td,
                    env=_minimal_env(),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_secs,
                )
            except subprocess.TimeoutExpired:
                return RewardResult(score=0.1, passed=False, breakdown={"compile": 0.2, "tests": -0.1}, reason="timeout")

            if run.returncode == 0:
                return RewardResult(score=1.0, passed=True, breakdown={"compile": 0.2, "tests": 0.8}, reason="all_tests_passed")
            return RewardResult(score=0.2, passed=False, breakdown={"compile": 0.2, "tests": 0.0}, reason="test_failed")
