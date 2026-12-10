#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec ./target/release/tsuki proxy --listen 127.0.0.1:8000 --upstream http://127.0.0.1:8001 --log-dir data/waking_logs "$@"
