#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
LONG="$ROOT/interactive/external_models/long_horizon"
RUN="$ROOT/interactive/external_models/run_r08_missing_30s.sh"
FINALIZE="$ROOT/interactive/external_models/finalize_r08_missing_30s.sh"

wait_for_file() {
  local file=$1 label=$2
  while ! test -e "$file"; do
    echo "[queue] waiting for $label"
    sleep 30
  done
}

# WorldCam was already launched interactively before this queue. Its runner
# writes the video atomically only after all 225 autoregressive blocks finish.
wait_for_file "$LONG/worldcam_r08_30/worldcam_r08_F.mp4" "WorldCam generation"
# The encoder writes to its final pathname, so wait for the producing process
# to exit as well before ffmpeg opens the file for generated-only extraction.
while pgrep -f '[w]orldcam_runner.py' >/dev/null; do
  echo "[queue] waiting for WorldCam encode"
  sleep 5
done
if ! test -s "$LONG/worldcam_r08_30/worldcam_r08_F_generated30s.mp4"; then
  "$FINALIZE" worldcam
fi

wait_for_file \
  "$ROOT/third_party/Astra/models/Astra/checkpoints/diffusion_pytorch_model.ckpt" \
  "Astra checkpoint"
if ! test -s "$LONG/astra_r08_30/astra_r08_F_generated30s.mp4"; then
  "$RUN" astra
  "$FINALIZE" astra
fi

wait_for_file \
  "$ROOT/third_party/Matrix-Game/Matrix-Game-2/Matrix-Game-2.0/base_distilled_model/base_distill.safetensors" \
  "Matrix Game 2 checkpoint"
if ! test -s "$LONG/matrixgame2_r08_30/matrixgame2_r08_F_generated30s.mp4"; then
  "$RUN" matrix2
  "$FINALIZE" matrix2
fi

wait_for_file \
  "$ROOT/third_party/YUME/Yume-5B-720P/diffusion_pytorch_model.safetensors" \
  "Yume checkpoint"
if ! test -s "$LONG/yume_r08_30/yume_r08_F_generated30s.mp4"; then
  "$RUN" yume
  "$FINALIZE" yume
fi

wait_for_file \
  "$ROOT/third_party/HY-WorldPlay/weights/.r08_download_complete" \
  "HY-WorldPlay dependencies"
if ! test -s "$LONG/worldplay_r08_30/worldplay_r08_F_generated30s.mp4"; then
  "$RUN" worldplay
  "$FINALIZE" worldplay
fi

"$ROOT/interactive/external_models/make_r08_sota_30s.sh"
echo "[queue] all five true 30-second generations and comparison are complete"
