#!/bin/bash
# One GPU claims independent detector shards from the shared TF step-500 pool.
set -uo pipefail

: "${TF_METRIC_GPU:?TF_METRIC_GPU must be set}"
ROOT=/projects/u6ye/u6qf/ode14e_straggler
CODE=$ROOT/runtime/ARRWM
OUT=$ROOT/tf_ablation/eval_step500/scoring
CONFIG=$OUT/panel32_ode_step500_eval_config.json
CLAIMS=$OUT/metric_claims
MODELS=ours_kl4rung,ours_mse4rung
PY=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
TASKS=(cpu style control geometry conjuration-audit conjuration-full-window longreloc)
COUNTS=(32 32 32 64 64 64 32)
TOTAL=320

test -f "$OUT/logs/SETUP_COMPLETE" || exit 1
mkdir -p "$CLAIMS" "$OUT/markers" "$OUT/raw_shards" \
  "$OUT/conjuration_v2_audit" "$OUT/conjuration_v2_full_window/score_shards" \
  "$OUT/conjuration_v2_full_window/evidence" "$OUT/long_relocation"
export ARR="$CODE" PANEL32_EVAL_CONFIG="$CONFIG" FLEET30S_MODELS="$MODELS"
export PYTHONPATH="$CODE/grids/eval:$CODE/code_release${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$(dirname "$PY"):$PATH"
export TORCH_HOME=/projects/public/u6qf/u6qf_xfer/torch_home
export HF_HOME=$ROOT/runtime/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DINO_CHECKPOINT=/projects/public/u6qf/u6qf_xfer/torch_home/hub/checkpoints/dinov2_vits14_pretrain.pth
EVAL_CACHE=/tmp/arrwm_tf500metrics_${SLURM_JOB_ID:-local}_$(hostname)_g${TF_METRIC_GPU}
export XDG_CACHE_HOME=$EVAL_CACHE/xdg
export TORCHINDUCTOR_CACHE_DIR=$EVAL_CACHE/torchinductor
export TRITON_CACHE_DIR=$EVAL_CACHE/triton
export TMPDIR=$EVAL_CACHE/tmp
mkdir -p "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "$CODE"

decode_unit() {
  local value=$1 base=0 index count
  for index in "${!TASKS[@]}"; do
    count=${COUNTS[$index]}
    if [ "$value" -lt $((base + count)) ]; then
      UNIT_TASK=${TASKS[$index]}
      UNIT_SHARD=$((value - base))
      return 0
    fi
    base=$((base + count))
  done
  return 1
}

run_unit() {
  local task=$1 shard=$2 log=$3
  case "$task" in
    cpu)
      "$PY" grids/eval/final_v2_cpu.py --out "$OUT" --models "$MODELS" \
        --shard-index "$shard" --shard-count 32 >"$log" 2>&1
      ;;
    style)
      CUDA_VISIBLE_DEVICES="$TF_METRIC_GPU" "$PY" grids/eval/final_v2_style.py \
        --out "$OUT" --models "$MODELS" --shard-index "$shard" \
        --shard-count 32 >"$log" 2>&1
      ;;
    control)
      CUDA_VISIBLE_DEVICES="$TF_METRIC_GPU" "$PY" grids/eval/final_v2_control.py \
        --out "$OUT" --models "$MODELS" --shard-index "$shard" \
        --shard-count 32 >"$log" 2>&1
      ;;
    geometry)
      CUDA_VISIBLE_DEVICES="$TF_METRIC_GPU" "$PY" grids/eval/final_v3_quality_gpu.py \
        --out "$OUT" --metric geometry --models "$MODELS" \
        --shard-index "$shard" --shard-count 64 >"$log" 2>&1
      ;;
    conjuration-audit)
      CUDA_VISIBLE_DEVICES="$TF_METRIC_GPU" "$PY" grids/eval/panel32_conjuration_v2_audit.py \
        --eval-root "$OUT" --output "$OUT/conjuration_v2_audit" \
        --models "$MODELS" --shard-index "$shard" --shard-count 64 \
        >"$log" 2>&1
      ;;
    conjuration-full-window)
      CUDA_VISIBLE_DEVICES="$TF_METRIC_GPU" "$PY" \
        grids/eval/panel32_conjuration_v2_full_window_triage.py score \
        --manifest "$OUT/candidate_video_manifest.csv" \
        --output "$OUT/conjuration_v2_full_window/score_shards/shard$(printf '%03d' "$shard").csv" \
        --evidence-dir "$OUT/conjuration_v2_full_window/evidence" \
        --shard-index "$shard" --shard-count 64 --queue-threshold 0.10 \
        >"$log" 2>&1
      ;;
    longreloc)
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        "$PY" grids/eval/iclr_long_relocation.py \
        --manifest "$OUT/candidate_video_manifest.csv" --out "$OUT/long_relocation" \
        --shard-index "$shard" --shard-count 32 --workers 4 >"$log" 2>&1
      ;;
    *) return 2 ;;
  esac
}

offset=$(( (RANDOM * 32768 + RANDOM) % TOTAL ))
rc=0
while true; do
  claimed=""
  for i in $(seq 0 $((TOTAL - 1))); do
    unit=$(( (offset + i) % TOTAL ))
    decode_unit "$unit" || exit 2
    marker="$OUT/markers/${UNIT_TASK}_shard${UNIT_SHARD}.COMPLETE"
    [ -f "$marker" ] && continue
    claim="$CLAIMS/${UNIT_TASK}_shard${UNIT_SHARD}"
    [ -d "$claim" ] && continue
    if mkdir "$claim" 2>/dev/null; then claimed=$unit; break; fi
  done
  [ -n "$claimed" ] || break
  marker="$OUT/markers/${UNIT_TASK}_shard${UNIT_SHARD}.COMPLETE"
  failed="$OUT/markers/${UNIT_TASK}_shard${UNIT_SHARD}.FAILED"
  mkdir -p "$OUT/logs/$UNIT_TASK"
  log="$OUT/logs/$UNIT_TASK/shard${UNIT_SHARD}.log"
  find "$failed" -delete 2>/dev/null || true
  echo "TF500_METRIC_START task=$UNIT_TASK shard=$UNIT_SHARD gpu=$TF_METRIC_GPU host=$(hostname) $(date -Is)"
  if run_unit "$UNIT_TASK" "$UNIT_SHARD" "$log"; then
    touch "$marker"
    echo "TF500_METRIC_COMPLETE task=$UNIT_TASK shard=$UNIT_SHARD $(date -Is)"
  else
    unit_rc=$?
    touch "$failed"
    echo "TF500_METRIC_FAILED task=$UNIT_TASK shard=$UNIT_SHARD rc=$unit_rc log=$log" >&2
    rc=1
  fi
  offset=$(( (claimed + 1) % TOTAL ))
done
exit "$rc"
