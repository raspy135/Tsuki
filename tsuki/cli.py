"""Tsuki (月) CLI entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .proxy import serve_proxy


def cmd_logs(log_dir: Path, user: str | None = None) -> None:
    if not log_dir.exists():
        print(f"No waking logs yet in {log_dir}")
        return
    if user:
        files = sorted((log_dir / user).glob("*.jsonl"))
    else:
        files = sorted(log_dir.rglob("*.jsonl"))
    if not files:
        print(f"No waking logs yet in {log_dir}")
        return
    total = aborts = retries = max_tok = loops = tools = tool_rec = 0
    by_user: dict[str, int] = {}
    for fp in files:
        n = 0
        rel = fp.relative_to(log_dir)
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                n += 1
                total += 1
                u = str(rec.get("user") or fp.parent.name)
                by_user[u] = by_user.get(u, 0) + 1
                sig = rec.get("signals") or {}
                aborts += int(bool(sig.get("client_aborted")))
                retries += int(bool(sig.get("is_retry")))
                max_tok += int(bool(sig.get("hit_max_tokens")))
                loops += int(bool(sig.get("has_loop_suspect")))
                tools += int(bool(sig.get("has_tool_calls")))
                tool_rec += int(bool(sig.get("tool_error_in_prompt")))
        print(f"  {rel}: {n} turns ({fp.stat().st_size / 1024:.1f} KiB)")
    print(
        f"Total: {total} turns | users={by_user} | tools={tools} | tool_err_recoveries={tool_rec} | "
        f"retries={retries} | aborts={aborts} | max_tok={max_tok} | loop_suspects={loops}"
    )


def _parse_csv(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        for part in item.split(","):
            s = part.strip()
            if s:
                out.append(s)
    return out


def _parse_user_keys(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tsuki", description="Tsuki (月) — Overnight RLVR/GRPO trainer & waking-log proxy")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_proxy = sub.add_parser("proxy", help="Run transparent OpenAI waking-log proxy")
    p_proxy.add_argument("--listen", default="0.0.0.0:8000", help="Bind host:port (default 0.0.0.0:8000)")
    p_proxy.add_argument("--upstream", default="http://127.0.0.1:8001", help="Upstream OpenAI server URL")
    p_proxy.add_argument("--log-dir", default="data/waking_logs", help="Directory for per-user daily JSONL waking logs")
    p_proxy.add_argument("--redact", action="append", default=[], help="Optional regex pattern to redact (repeatable)")
    p_proxy.add_argument("--user-key", action="append", default=[], help="Map exact API key to user: KEY=USER (repeatable)")
    p_proxy.add_argument("--log-users", action="append", default=[], help="Only log these users (comma-separated or repeatable)")
    p_proxy.add_argument("--ignore-users", action="append", default=[], help="Never log these users (comma-separated or repeatable)")

    p_logs = sub.add_parser("logs", help="Summarize captured daytime waking logs")
    p_logs.add_argument("--log-dir", default="data/waking_logs", help="Directory containing JSONL waking logs")
    p_logs.add_argument("--user", default=None, help="Filter summary to a single user")

    args = ap.parse_args(argv)
    if args.cmd == "proxy":
        log_users = _parse_csv(args.log_users) or None
        ignore_users = _parse_csv(args.ignore_users)
        serve_proxy(
            listen=args.listen,
            upstream=args.upstream,
            log_dir=args.log_dir,
            redact=args.redact,
            user_keys=_parse_user_keys(args.user_key),
            log_users=log_users,
            ignore_users=ignore_users,
        )
    elif args.cmd == "logs":
        cmd_logs(Path(args.log_dir), user=args.user)


if __name__ == "__main__":
    main()
