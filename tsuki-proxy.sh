#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# Settings (address, port, model server, dream time) come from tsuki.env; see tsuki.env.example.
PY="$(command -v python3 || command -v python || true)"
if [[ -z "$PY" ]]; then echo "tsuki-proxy: Python 3.11+ is needed (python3 not found)" >&2; exit 1; fi
exec "$PY" -m tsuki proxy "$@"
