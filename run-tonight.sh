#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec ./target/release/tsuki sleep --opsd --auto-promote --consolidate-skills "$@"
