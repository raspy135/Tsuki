#!/usr/bin/env bash
# Install the DGX Spark production hardening for the Tsuki nightly pipeline:
#   1. hardened smalltide-tsuki.service (staggered boot load, OOM protection)
#   2. tsuki-server-watchdog.sh + every-minute user crontab entry
# Idempotent; safe to re-run after pulling updates.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_DIR="$HOME/.config/systemd/user"
WATCHDOG="$REPO/deploy/tsuki-server-watchdog.sh"

mkdir -p "$UNIT_DIR" "$REPO/runs"

# 1. Unit file (backup any hand-edited copy once).
if [[ -f "$UNIT_DIR/smalltide-tsuki.service" ]] && ! cmp -s "$REPO/deploy/smalltide-tsuki.service" "$UNIT_DIR/smalltide-tsuki.service"; then
  cp -a "$UNIT_DIR/smalltide-tsuki.service" "$UNIT_DIR/smalltide-tsuki.service.bak-$(date +%Y%m%d-%H%M%S)"
fi
install -m 0644 "$REPO/deploy/smalltide-tsuki.service" "$UNIT_DIR/smalltide-tsuki.service"

# 2. Watchdog script + cron entry (every minute, flock-guarded inside).
chmod +x "$WATCHDOG"
CRON_LINE="* * * * * $WATCHDOG >/dev/null 2>&1"
if ! crontab -l 2>/dev/null | grep -qF "tsuki-server-watchdog.sh"; then
  ( crontab -l 2>/dev/null; echo "# Tsuki server watchdog (GB10 OOM recovery, 2026-12-19)"; echo "$CRON_LINE" ) | crontab -
  echo "[install] added watchdog cron entry"
fi

# 3. Reload + restart the service if the user bus is alive.
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
if systemctl --user is-system-running >/dev/null 2>&1; then
  systemctl --user daemon-reload
  systemctl --user enable --now smalltide-tsuki.service >/dev/null 2>&1 || true
  echo "[install] systemd user service reloaded/enabled"
else
  echo "[install] user bus dead — watchdog cron will restore the server on its next tick"
fi

echo "[install] done"