#!/usr/bin/env bash
set -euo pipefail

# Tsuki (月) — One-Command Linux / DGX Spark Installer
# Works on x86_64 and aarch64 (NVIDIA DGX Spark GB10 sm_121) CUDA machines.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SMALLTIDE_DIR="${SMALLTIDE_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)/smalltide}"
DREAM_TIME="00:00"
IDLE_MINS="20"
NO_SCHEDULE=0
NO_ENV_PATCH=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smalltide-dir) SMALLTIDE_DIR="$2"; shift 2 ;;
    --dream-time)    DREAM_TIME="$2"; shift 2 ;;
    --idle-mins)     IDLE_MINS="$2"; shift 2 ;;
    --no-schedule)   NO_SCHEDULE=1; shift ;;
    --no-env-patch)  NO_ENV_PATCH=1; shift ;;
    -h|--help)
      echo "Usage: ./install.sh [--smalltide-dir DIR] [--dream-time HH:MM] [--idle-mins N] [--no-schedule] [--no-env-patch]"
      exit 0 ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

echo "=== Tsuki (月) Linux Installer ==="
echo "  Tsuki dir     : $SCRIPT_DIR"
echo "  SmallTide dir : $SMALLTIDE_DIR"

if [[ ! -d "$SMALLTIDE_DIR/crates/smalltide-core" ]]; then
  echo "ERROR: SmallTide checkout not found at $SMALLTIDE_DIR" >&2
  echo "Clone SmallTide side-by-side: git clone https://github.com/raspy135/SmallTide.git ../smalltide" >&2
  exit 1
fi

# Detect CUDA compute capability (e.g. 12.1 -> sm_121 on DGX Spark, 12.0 -> sm_120 on Blackwell)
if [[ -z "${SMALLTIDE_CUDA_ARCH:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  if [[ -n "$CC" ]]; then
    export SMALLTIDE_CUDA_ARCH="sm_${CC}"
    echo "  Detected GPU  : $SMALLTIDE_CUDA_ARCH"
  fi
fi

# Ensure directories exist
mkdir -p "$SCRIPT_DIR/overlays" "$SCRIPT_DIR/skills" "$SCRIPT_DIR/reports" "$SCRIPT_DIR/data/waking_logs"

echo "[1/3] Building pure-Rust tsuki (release)..."
(cd "$SCRIPT_DIR" && cargo build --release)

# Patch SmallTide .env.qwen4* presets with SMALLTIDE_OVERLAY
OVERLAY_TARGET="$SCRIPT_DIR/overlays/current/overlay.safetensors"
if [[ "$NO_ENV_PATCH" -eq 0 ]]; then
  echo "[2/3] Wiring SMALLTIDE_OVERLAY into SmallTide .env.qwen4* files..."
  for envf in "$SMALLTIDE_DIR"/.env.qwen4*; do
    [[ -f "$envf" ]] || continue
    [[ "$envf" == *.example || "$envf" == *.bak ]] && continue
    if ! grep -q '^SMALLTIDE_OVERLAY=' "$envf"; then
      cp "$envf" "${envf}.bak"
      printf '\nSMALLTIDE_OVERLAY=%s\n' "$OVERLAY_TARGET" >> "$envf"
      echo "  patched $envf (backup: ${envf}.bak)"
    fi
  done
else
  echo "[2/3] Skipping .env patch (--no-env-patch)"
fi

if [[ "$NO_SCHEDULE" -eq 0 ]]; then
  echo "[3/3] Registering nightly cron job (${DREAM_TIME}, idle >= ${IDLE_MINS} min)..."
  (cd "$SCRIPT_DIR" && ./target/release/tsuki schedule install --time "$DREAM_TIME" --idle-mins "$IDLE_MINS") || true
else
  echo "[3/3] Skipping cron registration (--no-schedule)"
fi

chmod +x "$SCRIPT_DIR/tsuki-proxy.sh" "$SCRIPT_DIR/run-tonight.sh" 2>/dev/null || true

echo ""
echo "=== Tsuki ready on Linux! ==="
echo "  Proxy (daytime) : ./tsuki-proxy.sh"
echo "  Dream (manual)  : ./run-tonight.sh"
echo "  Status          : ./target/release/tsuki status"
