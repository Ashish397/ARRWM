#!/bin/bash
# One GPU repeatedly claims an ungenerated (arm, action, context) Panel32 unit.
set -uo pipefail

: "${TF_EVAL_NODE_STAGE:?TF_EVAL_NODE_STAGE must be set}"
ROOT=/projects/u6ye/u6qf/ode14e_straggler
CODE=$ROOT/runtime/ARRWM
PORTABLE=$ROOT/runtime/panel32_portable
OUTROOT=$ROOT/tf_ablation/eval_step500
CLAIMS=$OUTROOT/generation_claims
PY=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
PANEL=$CODE/grids/eval/panel32_locked_v3.json
SOURCE=$PORTABLE/panel32_source_provenance.json
BUNDLES=$PORTABLE/panel32_seed_bundles.json
TEACHER=$TF_EVAL_NODE_STAGE/causal_lora_step0005000.pt
CONFIG=$CODE/configs/ar_eval_dmd_student.yaml
ACTIONS=(F FR R BR B BL L FL N)
TOTAL_UNITS=576

for file in "$PY" "$PANEL" "$SOURCE" "$BUNDLES" "$TEACHER" "$CONFIG" \
  "$TF_EVAL_NODE_STAGE/tf10k.pt" "$TF_EVAL_NODE_STAGE/tfkl10k.pt"; do
  test -s "$file" || { echo "missing runtime input: $file" >&2; exit 1; }
done
test -d "$TF_EVAL_NODE_STAGE/Wan2.1-T2V-1.3B"
mkdir -p "$CLAIMS"

export PYTHONPATH="$ROOT/runtime/python_packages:$CODE:$CODE/action-forcing"
export PATH="$(dirname "$PY"):$PATH"
export HF_HOME=$ROOT/runtime/hf_cache
export TORCH_HOME=$ROOT/runtime/torch_home
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export EVAL_SPAN_MATCH_TRAINING=1
export WORLD_SIZE=1 RANK=0 LOCAL_RANK=0
unset ODE_ACTION_CFG ODE_EMDHEAD ODE_EMDREMAP ODE_EMDREMAP_ASENS
unset ODE_FLOW_DET ODE_FLOW_REC ODE_FLOW_SEED ODE_GEXCL ODE_GEXCL_R0
unset ODE_KLTS_CKPT ODE_KLTS_FIXED ODE_REPNUDGE_ETA ODE_SAMPLER
unset ODE_SL_KMU ODE_SL_KSTD ODE_STAT_LOCK ODE_VRFM ODE_VRFM_ZDIM
unset AF_SNAPSHOT_STEPS AF_EVAL_STEPS

offset=$(( (RANDOM * 32768 + RANDOM) % TOTAL_UNITS ))
rc=0
while true; do
  unit=""
  for i in $(seq 0 $((TOTAL_UNITS - 1))); do
    candidate=$(( (offset + i) % TOTAL_UNITS ))
    [ -s "$CLAIMS/${candidate}.done" ] && continue
    [ -d "$CLAIMS/${candidate}" ] && continue
    if mkdir "$CLAIMS/${candidate}" 2>/dev/null; then
      unit=$candidate
      break
    fi
  done
  [ -n "$unit" ] || break

  arm_index=$((unit / 288))
  within=$((unit % 288))
  action_index=$((within / 32))
  shard_index=$((within % 32))
  action=${ACTIONS[$action_index]}
  case "$arm_index" in
    0)
      model=ours_tf_mse4rung
      objective=pointwise_mse
      checkpoint=$TF_EVAL_NODE_STAGE/tf10k.pt
      output=$OUTROOT/tf10k/fleet30s/$model
      ;;
    1)
      model=ours_tf_kl4rung
      objective=local_kl
      checkpoint=$TF_EVAL_NODE_STAGE/tfkl10k.pt
      output=$OUTROOT/tfkl10k/fleet30s/$model
      ;;
    *) echo "bad arm index $arm_index" >&2; exit 2 ;;
  esac
  mkdir -p "$output" "$OUTROOT/logs"
  log=$OUTROOT/logs/unit$(printf '%03d' "$unit")_${model}_${action}_s${shard_index}.log
  echo "TF500_UNIT_START unit=$unit model=$model action=$action shard=$shard_index host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?} $(date -Is)"
  "$PY" "$CODE/grids/eval/ode_panel32_runner.py" \
    --panel-manifest "$PANEL" \
    --source-provenance "$SOURCE" \
    --bundle-index "$BUNDLES" \
    --checkpoint "$checkpoint" \
    --teacher-checkpoint "$TEACHER" \
    --config "$CONFIG" \
    --wan-model-root "$TF_EVAL_NODE_STAGE" \
    --output "$output" \
    --model-id "$model" \
    --objective "$objective" \
    --action "$action" \
    --shard-count 32 \
    --shard-index "$shard_index" >"$log" 2>&1
  unit_rc=$?
  if [ "$unit_rc" -eq 0 ]; then
    printf 'unit=%s\nmodel=%s\naction=%s\nshard=%s\nhost=%s\ncompleted=%s\n' \
      "$unit" "$model" "$action" "$shard_index" "$(hostname)" "$(date -Is)" \
      >"$CLAIMS/${unit}.done"
    echo "TF500_UNIT_COMPLETE unit=$unit model=$model action=$action shard=$shard_index $(date -Is)"
  else
    printf 'unit=%s\nmodel=%s\naction=%s\nshard=%s\nhost=%s\nrc=%s\nfailed=%s\n' \
      "$unit" "$model" "$action" "$shard_index" "$(hostname)" "$unit_rc" "$(date -Is)" \
      >"$CLAIMS/${unit}.fail"
    echo "TF500_UNIT_FAILED unit=$unit model=$model action=$action shard=$shard_index rc=$unit_rc log=$log" >&2
    rc=1
  fi
  offset=$(( (unit + 1) % TOTAL_UNITS ))
done

exit "$rc"

