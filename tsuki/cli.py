"""Tsuki (月) CLI entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .proxy import serve_proxy


def cmd_logs(log_dir: Path) -> None:
    if not log_dir.exists():
        print(f"No waking logs yet in {log_dir}")
        return
    files = sorted(log_dir.glob("*.jsonl"))
    if not files:
        print(f"No waking logs yet in {log_dir}")
        return
    total = aborts = retries = max_tok = loops = tools = tool_rec = 0
    for fp in files:
        n = 0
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
                sig = rec.get("signals") or {}
                aborts += int(bool(sig.get("client_aborted")))
                retries += int(bool(sig.get("is_retry")))
                max_tok += int(bool(sig.get("hit_max_tokens")))
                loops += int(bool(sig.get("has_loop_suspect")))
                tools += int(bool(sig.get("has_tool_calls")))
                tool_rec += int(bool(sig.get("tool_error_in_prompt")))
        print(f"  {fp.name}: {n} turns ({fp.stat().st_size / 1024:.1f} KiB)")
    print(
        f"Total: {total} turns | tools={tools} | tool_err_recoveries={tool_rec} | "
        f"retries={retries} | aborts={aborts} | max_tok={max_tok} | loop_suspects={loops}"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tsuki", description="Tsuki (月) — Overnight RLVR/GRPO trainer & waking-log proxy")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_proxy = sub.add_parser("proxy", help="Run transparent OpenAI waking-log proxy")
    p_proxy.add_argument("--listen", default="127.0.0.1:8001", help="Bind host:port (default 127.0.0.1:8001)")
    p_proxy.add_argument("--upstream", default="http://127.0.0.1:8000", help="Upstream OpenAI server URL")
    p_proxy.add_argument("--log-dir", default="data/waking_logs", help="Directory for daily JSONL waking logs")
    p_proxy.add_argument("--redact", action="append", default=[], help="Optional regex pattern to redact (repeatable)")

    p_logs = sub.add_parser("logs", help="Summarize captured daytime waking logs")
    p_logs.add_argument("--log-dir", default="data/waking_logs", help="Directory containing JSONL waking logs")

    args = ap.parse_args(argv)
    if args.cmd == "proxy":
        serve_proxy(
            listen=args.listen,
            upstream=args.upstream,
            log_dir=args.log_dir,
            redact=args.redact,
        )
    elif args.cmd == "logs":
        cmd_logs(Path(args.log_dir))


if __name__ == "__main__":
    main()
