#!/usr/bin/env bash
# 30 s compass fleets (32 contexts x 8 commands + no-op) for the distilled
# baselines, on the local seed65 clips. One model per invocation; model is
# loaded once per process. Outputs under logs/eval_final/fleet30s/<model>/.
#   usage: run_fleet_30s.sh {lingbot|dreamx|minwm|matrix2} [WINDOWS] [DIRS]
#   e.g.   run_fleet_30s.sh lingbot 0,1 F,L,N        (smoke)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
FLASH="$HOME/miniconda3/envs/flash/bin"
OUT="${FLEET_OUT:-$ROOT/logs/eval_final/fleet30s}"
SEED_DIR="${SEED_DIR:-$ROOT/analysis/eval_final/seed65_e1}"
WINDOWS_JSON="${WINDOWS_JSON:-$ROOT/experiments/e1/scene_shortlist/e1_32_windows.json}"
W=${2:-$(python3 -c "import json,sys; print(','.join(w['uid'] for w in json.load(open(sys.argv[1]))))" "$WINDOWS_JSON")}
D=${3:-F,FR,R,BR,B,BL,L,FL,N}
mkdir -p "$OUT" "$ROOT/logs/fleet30s"

case "${1:-}" in
  lingbot)
    cd "$ROOT/third_party/lingbot-world-v2"
    AF_ROOT="$ROOT" LB_WINDOWS="$W" LB_DIRS="$D" LB_OUT="$OUT/lingbot" LB_SEED_DIR="$SEED_DIR" LB_OFFLOAD="${LB_OFFLOAD:-1}" \
      "$FLASH/python" "$ROOT/code_release/baselines/lingbot_runner.py"
    ;;
  dreamx)
    cd "$ROOT/third_party/DreamX-World"
    AF_ROOT="$ROOT" DX_WINDOWS="$W" DX_DIRS="$D" DX_OUT="$OUT/dreamx" DX_SEED_DIR="$SEED_DIR" \
      "$FLASH/python" "$ROOT/code_release/baselines/dreamx_runner.py"
    ;;
  minwm)
    # 124 latents = 4 seed + 120 generated = 480 generated frames (30 s); 13 seed frames from seed65.
    cd "$ROOT/third_party/minWM"
    AF_ROOT="$ROOT" MW_WINDOWS="$W" MW_DIRS="${D//N/NOOP}" MW_NUMLAT=124 MW_OUT="$OUT/minwm" \
      MW_SEED_FMT="$SEED_DIR/seed65_{wi}.mp4" MW_CPU_T5=1 \
      "$FLASH/python" "$ROOT/third_party/minWM/minwm_runner.py"
    ;;
  matrix2)
    # 189 latents -> 753 frames @25fps native (30 s generated after the first frame).
    cd "$ROOT/third_party/Matrix-Game/Matrix-Game-2"
    AF_ROOT="$ROOT" MG_WINDOWS="$W" MG_DIRS="${D//N/NOOP}" MG_NUMLAT=189 MG_OUT="$OUT/matrixgame2" MG_SEED_FMT="$SEED_DIR/seed65_{wi}.mp4" \
      PYTHONPATH="$PWD" "$FLASH/python" "$ROOT/code_release/baselines/matrixgame_runner.py"
    ;;
  *) echo "usage: $0 {lingbot|dreamx|minwm|matrix2} [WINDOWS] [DIRS]" >&2; exit 2;;
esac
