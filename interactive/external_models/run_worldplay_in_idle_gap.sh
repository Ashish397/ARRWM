#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
CKPT="$ROOT/third_party/HY-WorldPlay/weights/ar_distilled_action_model/model.safetensors"
RUN="$ROOT/interactive/external_models/run_r08_missing_30s.sh"
FINALIZE="$ROOT/interactive/external_models/finalize_r08_missing_30s.sh"
OUTPUT="$ROOT/interactive/external_models/long_horizon/worldplay_r08_30/worldplay_r08_F_generated30s.mp4"

POLL_SECONDS=${GPU_IDLE_POLL_SECONDS:-10}
REQUIRED_IDLE_SECONDS=${GPU_IDLE_REQUIRED_SECONDS:-300}
idle_seconds=0
last_report=-1

echo "[worldplay-gap] waiting for the distilled checkpoint and a ${REQUIRED_IDLE_SECONDS}s GPU gap"

while true; do
  compute_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | tr -d '[:space:]' || true)

  if test -z "$compute_pids"; then
    idle_seconds=$((idle_seconds + POLL_SECONDS))
    if test "$idle_seconds" -gt "$REQUIRED_IDLE_SECONDS"; then
      idle_seconds=$REQUIRED_IDLE_SECONDS
    fi
  else
    if test "$idle_seconds" -ne 0; then
      echo "[worldplay-gap] GPU activity detected (PIDs: $compute_pids); resetting idle timer"
    fi
    idle_seconds=0
  fi

  checkpoint_ready=false
  if test -s "$CKPT"; then
    checkpoint_ready=true
  fi

  report=$((idle_seconds / 60))
  if test "$report" -ne "$last_report"; then
    echo "[worldplay-gap] idle=${idle_seconds}/${REQUIRED_IDLE_SECONDS}s checkpoint_ready=$checkpoint_ready"
    last_report=$report
  fi

  if test "$checkpoint_ready" = true && test "$idle_seconds" -ge "$REQUIRED_IDLE_SECONDS"; then
    break
  fi
  sleep "$POLL_SECONDS"
done

echo "[worldplay-gap] five-minute gap confirmed; starting distilled WorldPlay"
started=$(date +%s)
set +e
"$RUN" worldplay
status=$?
set -e
elapsed=$(($(date +%s) - started))

if test "$status" -ne 0; then
  echo "[worldplay-gap] FAIL status=$status elapsed=${elapsed}s (300s limit)" >&2
  exit "$status"
fi
if test "$elapsed" -gt 300; then
  echo "[worldplay-gap] FAIL elapsed=${elapsed}s exceeds the 300s limit" >&2
  exit 1
fi

"$FINALIZE" worldplay
test -s "$OUTPUT"
ffprobe -v error -select_streams v:0 \
  -show_entries stream=width,height,r_frame_rate,nb_frames \
  -show_entries format=duration -of default=nw=1 "$OUTPUT"
echo "[worldplay-gap] PASS elapsed=${elapsed}s output=$OUTPUT"
