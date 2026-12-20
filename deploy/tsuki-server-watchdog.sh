#!/usr/bin/env bash
# Tsuki server watchdog — keeps the SmallTide Qwen4 server on :8001 alive.
#
# Why: on 2026-12-18/19 the GB10 OOM-killed user@1000.service six minutes
# after boot, taking smalltide-tsuki.service (and the session bus) with it.
# The server survived only because it had been re-launched by hand. This
# watchdog runs every minute from the user crontab and restores the server
# through whichever path is still alive:
#   1. systemd user service  (bus up)
#   2. direct nohup launch   (bus dead — the OOM scenario)
#
# Installed by deploy/install-dgx-spark.sh; safe to run by hand.
set -uo pipefail

LOG="$HOME/Tsuki/runs/server-watchdog.log"
URL=http://127.0.0.1:8001/health
BIN="$HOME/smalltide/target/release/smalltide-cli"
ENVFILE="$HOME/smalltide/.env.qwen4.dgx-spark.tsuki"
LOCK=/tmp/tsuki-server-watchdog.lock
XDG_RUNTIME_DIR="/run/user/$(id -u)"
export XDG_RUNTIME_DIR
export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"

mkdir -p "$(dirname "$LOG")"
exec 9>"$LOCK"
flock -n 9 || exit 0

# Healthy? Nothing to do.
if curl -sf -m 5 "$URL" >/dev/null 2>&1; then
  exit 0
fi

# Duplicate-launch guard (2026-12-19): a healthy check fails for the first
# ~1-2 min while SmallTide maps ~52 GiB of unified memory, so an unguarded
# watchdog launched a nohup copy alongside the systemd service — two
# 52 GiB mappings on the 122 GiB GB10 and immediate OOM. If ANY instance
# is already running (or systemd is starting one), do nothing: wait for
# it to finish mapping instead of stacking a second allocation.
if pgrep -f "smalltide-cli serve $ENVFILE" >/dev/null 2>&1; then
  echo "$(date -Is) [watchdog] instance already running but :8001 unresponsive — waiting for it to map, not launching a duplicate" >> "$LOG"
  exit 0
fi
if systemctl --user is-active smalltide-tsuki.service 2>/dev/null | grep -qE '^(active|activating|deactivating)$'; then
  echo "$(date -Is) [watchdog] systemd unit is starting — waiting, not launching a duplicate" >> "$LOG"
  exit 0
fi

ts="$(date -Is)"
echo "$ts [watchdog] :8001 down — attempting restore" >> "$LOG"

# Memory guard: never launch a ~52 GiB mapping into a machine that is
# already low on unified memory (that is what tipped the box into OOM).
avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
if [ "${avail_kb:-0}" -lt 32768000 ]; then
  echo "$ts [watchdog] MemAvailable ${avail_kb} KiB < 32 GiB — deferring launch to avoid OOM" >> "$LOG"
  exit 0
fi

# Path 1: systemd user service (session bus alive).
if systemctl --user is-system-running >/dev/null 2>&1; then
  systemctl --user restart smalltide-tsuki.service >> "$LOG" 2>&1
  echo "$ts [watchdog] restarted via systemd user service" >> "$LOG"
  exit 0
fi

# Path 2: bus dead (user manager OOM-killed). Launch directly, like the unit.
# (pgrep guard above already ran; re-check in case a race appeared.)
if pgrep -f "smalltide-cli serve $ENVFILE" >/dev/null 2>&1; then
  echo "$ts [watchdog] process appeared during restore — not launching a duplicate" >> "$LOG"
  exit 0
fi

cd "$HOME/smalltide" || exit 1
nohup "$BIN" serve "$ENVFILE" >> /tmp/smalltide-tsuki.log 2>&1 &
echo "$ts [watchdog] launched server directly (pid $!, bus dead)" >> "$LOG"