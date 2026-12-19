#!/usr/bin/env bash
# Tsuki nightly dream — scheduled every 2 days via cron (daily entry, parity-gated).
# Cron fires daily at 03:30; this script only proceeds when the epoch day is even,
# so the dream runs once every 48h. flock prevents overlap with a manual run.
set -uo pipefail
cd /home/cpatriaw/Tsuki || exit 1

LOCK=/tmp/tsuki-night.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "$(date -Is) [tsuki-night] another tsuki night holds the lock; skipping" >> runs/cron-night.log
  exit 0
fi

day=$(( $(date +%s) / 86400 ))
if (( day % 2 != 0 )); then
  exit 0  # off day
fi

mkdir -p runs
echo "$(date -Is) [tsuki-night] starting (epoch-day $day)" >> runs/cron-night.log
./run-tonight.sh >> runs/cron-night.log 2>&1
rc=$?
echo "$(date -Is) [tsuki-night] finished rc=$rc" >> runs/cron-night.log
exit $rc