#!/bin/bash
# Four independent metric shards on the four GH200 GPUs of one u6ye node.
# Submit with METRIC_TASK and SHARD_COUNT exported and an array whose elements
# cover SHARD_COUNT / 4 batches.
#SBATCH --job-name=ode500-metric
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/%x_%A_%a.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/%x_%A_%a.err

set -euo pipefail

TASK=${METRIC_TASK:?METRIC_TASK is required}
SHARDS=${SHARD_COUNT:?SHARD_COUNT is required}
BATCH=${SLURM_ARRAY_TASK_ID:?array task is required}
MODELS=ours_kl4rung,ours_mse4rung
PY=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
export PATH="$(dirname "$PY"):$PATH"
CODE=/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM
OUT=/projects/u6ye/u6qf/ode14e_straggler/eval_step500_panel32
CONFIG=$OUT/panel32_ode_step500_eval_config.json

case "$TASK" in
  cpu|style|control|geometry|conjuration-audit|conjuration-full-window|longreloc) ;;
  *) echo "unsupported METRIC_TASK=$TASK" >&2; exit 2 ;;
esac
case "$SHARDS" in *[!0-9]*|'') echo "invalid SHARD_COUNT=$SHARDS" >&2; exit 2 ;; esac
test $((SHARDS % 4)) -eq 0
test "$BATCH" -lt $((SHARDS / 4))
test -f "$OUT/logs/SETUP_COMPLETE"

export ARR="$CODE"
export PANEL32_EVAL_CONFIG="$CONFIG"
export FLEET30S_MODELS="$MODELS"
export PYTHONPATH="$CODE/grids/eval:$CODE/code_release${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME=/projects/public/u6qf/u6qf_xfer/torch_home
export HF_HOME=/projects/u6ye/u6qf/ode14e_straggler/runtime/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DINO_CHECKPOINT=/projects/public/u6qf/u6qf_xfer/torch_home/hub/checkpoints/dinov2_vits14_pretrain.pth
EVAL_CACHE=/tmp/arrwm_ode500_eval_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}
export XDG_CACHE_HOME=$EVAL_CACHE/xdg
export TORCHINDUCTOR_CACHE_DIR=$EVAL_CACHE/torchinductor
export TRITON_CACHE_DIR=$EVAL_CACHE/triton
export TMPDIR=$EVAL_CACHE/tmp
mkdir -p "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR"
cleanup_eval_cache() {
  case "$EVAL_CACHE" in
    /tmp/arrwm_ode500_eval_*)
      [ ! -e "$EVAL_CACHE" ] || find "$EVAL_CACHE" -xdev -depth -delete
      ;;
    *) echo "refusing to clean unexpected eval cache: $EVAL_CACHE" >&2 ;;
  esac
}
trap cleanup_eval_cache EXIT
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8

cd "$CODE"
mkdir -p "$OUT/logs/$TASK" "$OUT/markers" "$OUT/long_relocation" \
  "$OUT/conjuration_v2_audit" "$OUT/conjuration_v2_full_window/score_shards" \
  "$OUT/conjuration_v2_full_window/evidence"

pids=()
labels=()
for lane in 0 1 2 3; do
  shard=$((BATCH * 4 + lane))
  marker="$OUT/markers/${TASK}_shard${shard}.COMPLETE"
  failed="$OUT/markers/${TASK}_shard${shard}.FAILED"
  log="$OUT/logs/$TASK/shard${shard}.log"
  if [ -f "$marker" ]; then
    echo "SKIP ${TASK}_shard${shard}: complete marker exists"
    continue
  fi
  rm -f "$marker" "$failed"
  case "$TASK" in
    cpu)
      ("$PY" grids/eval/final_v2_cpu.py --out "$OUT" --models "$MODELS" \
          --shard-index "$shard" --shard-count "$SHARDS" >"$log" 2>&1 \
        && touch "$marker" || { rc=$?; touch "$failed"; exit "$rc"; }) &
      ;;
    style)
      (CUDA_VISIBLE_DEVICES="$lane" "$PY" grids/eval/final_v2_style.py \
          --out "$OUT" --models "$MODELS" \
          --shard-index "$shard" --shard-count "$SHARDS" >"$log" 2>&1 \
        && touch "$marker" || { rc=$?; touch "$failed"; exit "$rc"; }) &
      ;;
    control)
      (CUDA_VISIBLE_DEVICES="$lane" "$PY" grids/eval/final_v2_control.py \
          --out "$OUT" --models "$MODELS" \
          --shard-index "$shard" --shard-count "$SHARDS" >"$log" 2>&1 \
        && touch "$marker" || { rc=$?; touch "$failed"; exit "$rc"; }) &
      ;;
    geometry)
      (CUDA_VISIBLE_DEVICES="$lane" "$PY" grids/eval/final_v3_quality_gpu.py \
          --out "$OUT" --metric geometry --models "$MODELS" \
          --shard-index "$shard" --shard-count "$SHARDS" >"$log" 2>&1 \
        && touch "$marker" || { rc=$?; touch "$failed"; exit "$rc"; }) &
      ;;
    conjuration-audit)
      (CUDA_VISIBLE_DEVICES="$lane" "$PY" grids/eval/panel32_conjuration_v2_audit.py \
          --eval-root "$OUT" --output "$OUT/conjuration_v2_audit" \
          --models "$MODELS" --shard-index "$shard" --shard-count "$SHARDS" \
          >"$log" 2>&1 \
        && touch "$marker" || { rc=$?; touch "$failed"; exit "$rc"; }) &
      ;;
    conjuration-full-window)
      (CUDA_VISIBLE_DEVICES="$lane" "$PY" \
          grids/eval/panel32_conjuration_v2_full_window_triage.py score \
          --manifest "$OUT/candidate_video_manifest.csv" \
          --output "$OUT/conjuration_v2_full_window/score_shards/shard$(printf '%03d' "$shard").csv" \
          --evidence-dir "$OUT/conjuration_v2_full_window/evidence" \
          --shard-index "$shard" --shard-count "$SHARDS" \
          --queue-threshold 0.10 >"$log" 2>&1 \
        && touch "$marker" || { rc=$?; touch "$failed"; exit "$rc"; }) &
      ;;
    longreloc)
      (OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        "$PY" grids/eval/iclr_long_relocation.py \
          --manifest "$OUT/candidate_video_manifest.csv" \
          --out "$OUT/long_relocation" --shard-index "$shard" \
          --shard-count "$SHARDS" --workers 4 >"$log" 2>&1 \
        && touch "$marker" || { rc=$?; touch "$failed"; exit "$rc"; }) &
      ;;
  esac
  pids+=("$!")
  labels+=("${TASK}_shard${shard}")
done

rc=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || { echo "FAILED ${labels[$i]}" >&2; rc=1; }
done
test "$rc" -eq 0
echo "ODE500_METRIC_BATCH_COMPLETE task=$TASK batch=$BATCH shards=$SHARDS $(date -Is)"
