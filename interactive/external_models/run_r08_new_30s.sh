#!/usr/bin/env bash
# 30-second forward rollouts on the r08 context for the two distilled baselines
# added 2026-09-12: LingBot-World-V2-1.3B-Causal-Fast and DreamX-World-5B.
# Both write into interactive/external_models/long_horizon/<model>_r08_30/.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
FLASH="$HOME/miniconda3/envs/flash/bin"
OUT="$ROOT/interactive/external_models/long_horizon"
IN="$ROOT/interactive/external_models/inputs/r08"
SEED_IMAGE="$ROOT/analysis/eval_final/seed65/seed65_r08_f0.png"
CAPTION=$(cat "$IN/caption.txt")

case "${1:-}" in
  lingbot)
    # 493 frames @16 fps -> 124 latent frames (multiple of chunk 4) = 1 seed + 492 generated. Pose-driven
    # forward trajectory (0.25 units/frame, +z in OpenCV c2w) in
    # inputs/r08/lingbot_forward_30s. Single GPU: no FSDP/ulysses.
    mkdir -p "$OUT/lingbot_r08_30"
    cd "$ROOT/third_party/lingbot-world-v2"
    PYTHONPATH="$PWD" "$FLASH/python" generate.py \
      --task i2v-1.3B --infer_mode causal_fast --size "480*832" \
      --ckpt_dir "$PWD/weights/lingbot-world-v2-1.3b-causal-fast" \
      --assets_dir "$PWD/weights/assets" \
      --image "$SEED_IMAGE" --action_path "$IN/lingbot_forward_30s" \
      --frame_num 493 --local_attn_size 18 --sink_size 6 \
      --base_seed 1 --prompt "$CAPTION" \
      --save_dir "$OUT/lingbot_r08_30" --save_file "$OUT/lingbot_r08_30/lingbot_r08_F.mp4"
    ;;
  dreamx)
    # 123 latent frames -> 489 pixel frames @16 fps (1 seed + 488 generated).
    # Fixed 704x1280 output; 4-step ladder; WASD "w" for the whole clip.
    mkdir -p "$OUT/dreamx_r08_30"
    cd "$ROOT/third_party/DreamX-World"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$PWD" "$FLASH/python" "$ROOT/interactive/external_models/dreamx_ar_lowmem.py" \
      --config_path configs/dreamx-ar/causal_camera_forcing_5b.yaml \
      --model_name "$PWD/weights/Wan2.2-TI2V-5B" \
      --transformer_path configs/dreamx-ar/ \
      --base_checkpoint_path "$PWD/weights/DreamX-World-5B/model.safetensors" \
      --data_path "$IN/dreamx_forward_30s.json" \
      --output_folder "$OUT/dreamx_r08_30" \
      --num_output_frames 123 --fps 16 --seed 1 \
      --color_correction_strength 1.0 --chunk_relative
    ;;
  *)
    echo "usage: $0 {lingbot|dreamx}" >&2
    exit 2
    ;;
esac
