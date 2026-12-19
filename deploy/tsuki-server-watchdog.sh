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

LOG=/home/cpatriaw/Tsuki/runs/server-watchdog.log
URL=http://127.0.0.1:8001/health
BIN=/home/cpatriaw/smalltide/target/release/smalltide-cli
ENVFILE=/home/cpatriaw/smalltide/.env.qwen4.dgx-spark.tsuki
LOCK=/tmp/tsuki-server-watchdog.lock
XDG_RUNTIME_DIR="/run/user/$(id -u)"
export XDG_RUNTIME_DIR

mkdir -p "$(dirname "$LOG")"
exec 9>"$LOCK"
flock -n 9 || exit 0

# Healthy? Nothing to do.
if curl -sf -m 5 "$URL" >/dev/null 2>&1; then
  exit 0
fi

ts="$(date -Is)"
echo "$ts [watchdog] :8001 down — attempting restore" >> "$LOG"

# Path 1: systemd user service (session bus alive).
if systemctl --user is-system-running >/dev/null 2>&1; then
  systemctl --user restart smalltide-tsuki.service >> "$LOG" 2>&1
  echo "$ts [watchdog] restarted via systemd user service" >> "$LOG"
  exit 0
fi

# Path 2: bus dead (user manager OOM-killed). Launch directly, like the unit.
if pgrep -f "smalltide-cli serve $ENVFILE" >/dev/null 2>&1; then
  echo "$ts [watchdog] process exists but :8001 unresponsive — leaving to Restart=always" >> "$LOG"
  exit 0
fi

cd /home/cpatriaw/smalltide || exit 1
nohup "$BIN" serve "$ENVFILE" >> /tmp/smalltide-tsuki.log 2>&1 &
echo "$ts [watchdog] launched server directly (pid $!, bus dead)" >> "$LOG"