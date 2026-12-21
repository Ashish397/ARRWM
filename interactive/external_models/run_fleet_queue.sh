#!/usr/bin/env bash
# Queue for the 30 s distilled-baseline fleets. Waits until no other compute
# process has used the GPU for GPU_IDLE_REQUIRED_SECONDS (default 60), then
# runs the smoke checks and the fleets back to back. Each step is skipped if
# its outputs already exist (the runners skip existing files themselves).
#   usage: nohup interactive/external_models/run_fleet_queue.sh > logs/fleet30s/queue.log 2>&1 &
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
FLEET="$ROOT/interactive/external_models/run_fleet_30s.sh"
LOG="$ROOT/logs/fleet30s"; mkdir -p "$LOG"
REQ=${GPU_IDLE_REQUIRED_SECONDS:-60}

wait_idle() {
  local idle=0
  while true; do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]')" ]; then
      idle=$((idle+5))
    else
      [ $idle -gt 0 ] && echo "[queue] GPU busy again; resetting idle timer $(date)"
      idle=0
    fi
    [ $idle -ge "$REQ" ] && return 0
    sleep 5
  done
}

step() {   # $1 label, rest = command
  local label=$1; shift
  echo "[queue] waiting for idle GPU before: $label $(date)"
  wait_idle
  echo "[queue] START $label $(date)"
  ( time "$@" ) > "$LOG/$label.log" 2>&1
  echo "[queue] END $label exit=$? $(date)"
}

# smoke checks: window r00, forward / left / no-op, short clips
# (smoke done manually 2026-09-13) FLEET_OUT=... step lingbot_smoke "$FLEET" lingbot a00 F,L,N
# (smoke done manually 2026-09-13) FLEET_OUT=... step dreamx_smoke  "$FLEET" dreamx  a00 F,L,N
# full fleets (32 windows x 9 commands each)
step lingbot_fleet "$FLEET" lingbot
step dreamx_fleet  "$FLEET" dreamx
step minwm_fleet   "$FLEET" minwm
step matrix2_fleet "$FLEET" matrix2
echo "[queue] ALL DONE $(date)"
