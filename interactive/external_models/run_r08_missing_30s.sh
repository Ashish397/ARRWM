#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
FLASH="$HOME/miniconda3/envs/flash/bin"
OUT="$ROOT/interactive/external_models/long_horizon"
SEED_VIDEO="$ROOT/analysis/eval_final/seed65/seed65_r08.mp4"
SEED_IMAGE="$ROOT/analysis/eval_final/seed65/seed65_r08_f0.png"
CAPTION="A sunny residential street in Manila under a clear blue sky. A white pickup truck and a white van are parked on the right of the dry worn road. Dense tropical greenery, a blue gate and a white building with balconies line the street, with power lines overhead. The quiet neighborhood has no visible pedestrians or moving vehicles. The first-person camera moves steadily forward."

case "${1:-}" in
  matrix2)
    mkdir -p "$OUT/matrixgame2_r08_30"
    cd "$ROOT/third_party/Matrix-Game/Matrix-Game-2"
    AF_ROOT="$ROOT" MG_WINDOWS=8 MG_DIRS=F MG_NUMLAT=189 \
      MG_OUT="$OUT/matrixgame2_r08_30" PYTHONPATH="$PWD" \
      "$FLASH/python" "$ROOT/code_release/baselines/matrixgame_runner.py"
    ;;
  worldcam)
    mkdir -p "$OUT/worldcam_r08_30"
    cd "$ROOT/third_party/WorldCam"
    AF_ROOT="$ROOT" WAN_MODELS="$ROOT/third_party/shared_models" \
      WC_WINDOWS=8 WC_DIRS=F WC_STEPT=0.02 WC_STEPR=1.5 \
      WC_ARSTEPS=225 WC_FPS=30 WC_OUT="$OUT/worldcam_r08_30" \
      WC_CAP="$CAPTION" PYTHONPATH="$PWD" \
      "$FLASH/python" "$ROOT/code_release/baselines/worldcam_runner.py"
    ;;
  yume)
    mkdir -p "$OUT/yume_r08_30/raw"
    cd "$ROOT/third_party/YUME"
    YUME_MODEL_DIR="$PWD/Yume-5B-720P" YUME_SKIP_CAPTIONER=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false \
      "$FLASH/torchrun" --nproc_per_node 1 --master_port 29728 \
      fastvideo/sample/sample_5b.py \
      --seed 43 --gradient_checkpointing --train_batch_size 1 \
      --max_sample_steps 600000 --mixed_precision bf16 --allow_tf32 \
      --video_output_dir "$OUT/yume_r08_30/raw" \
      --caption_path "$ROOT/interactive/external_models/inputs/r08/yume_forward_30s.txt" \
      --test_data_dir ./val --num_euler_timesteps 4 --rand_num_img 0.6 \
      --jpg_dir "$ROOT/interactive/external_models/inputs/r08/yume_jpg" \
      --prompt "$CAPTION" --t5_cpu --use_cpu_offload
    ;;
  astra)
    mkdir -p "$OUT/astra_r08_30"
    cd "$ROOT"
    PYTHONPATH="$ROOT/third_party/Astra:$ROOT/code_release/baselines/shims" \
      "$FLASH/python" interactive/external_models/run_astra_upstream.py \
      --condition_image "$SEED_IMAGE" --condition_video "$SEED_VIDEO" \
      --start_frame 0 --initial_condition_frames 4 --frames_per_generation 8 \
      --total_frames_to_generate 152 \
      --dit_path "$ROOT/third_party/Astra/models/Astra/checkpoints/diffusion_pytorch_model.ckpt" \
      --wan_model_path "$ROOT/third_party/shared_models/Wan2.1-T2V-1.3B" \
      --prompt "$CAPTION" --modality_type sekai --cam_type 1 \
      --output_path "$OUT/astra_r08_30/astra_r08_F_30s.mp4"
    ;;
  worldplay)
    mkdir -p "$OUT/worldplay_r08_30"
    cd "$ROOT/third_party/HY-WorldPlay"
    PYTHONPATH="$PWD" timeout --foreground --signal=TERM --kill-after=15s 300s \
      "$FLASH/torchrun" --nproc_per_node 1 --master_port 29628 \
      hyvideo/generate.py --prompt "$CAPTION" --resolution 480p \
      --model_path "$PWD/weights/HunyuanVideo-1.5" \
      --action_ckpt "$PWD/weights/ar_distilled_action_model/model.safetensors" \
      --model_type ar --image_path "$SEED_IMAGE" --pose w-183 \
      --video_length 733 --width 832 --height 480 --num_inference_steps 4 \
      --seed 1 --sr false --rewrite false --few_step true \
      --offloading true --group_offloading true \
      --transformer_resident_ar_rollout false \
      --output_path "$OUT/worldplay_r08_30"
    ;;
  *)
    echo "usage: $0 {matrix2|worldcam|yume|astra|worldplay}" >&2
    exit 2
    ;;
esac
