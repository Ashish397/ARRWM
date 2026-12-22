#!/bin/bash
# One u6ye GPU / one locked-panel context shard for the two step-500 ODE arms.
set -euo pipefail

: "${ARM:?ARM must be local_kl or pointwise_mse}"
: "${ACTION:?ACTION must be one of F FR R BR B BL L FL N}"
: "${SLURM_PROCID:?launch this worker with srun}"
SHARD_INDEX=$((${ODE_SHARD_BASE:-0} + SLURM_PROCID))
test "$SHARD_INDEX" -ge 0 -a "$SHARD_INDEX" -lt 32

case "$ACTION" in F|FR|R|BR|B|BL|L|FL|N) ;; *) echo "bad action $ACTION" >&2; exit 2 ;; esac

ROOT=/projects/u6ye/u6qf/ode14e_straggler
RUNTIME=$ROOT/runtime
ASSETS=${ODE_NODE_STAGE:-$RUNTIME}
CODE=$RUNTIME/ARRWM
PORTABLE=$RUNTIME/panel32_portable
STAGE=/projects/u6ye/u6qf/panel32_v3_stage
PY=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
PANEL=$CODE/grids/eval/panel32_locked_v3.json
SOURCE=$PORTABLE/panel32_source_provenance.json
BUNDLES=$PORTABLE/panel32_seed_bundles.json
TEACHER=$ASSETS/causal_lora_step0005000.pt
CONFIG=$CODE/configs/ar_eval_dmd_student.yaml

case "$ARM" in
  local_kl)
    MODEL_ID=ours_kl4rung
    OBJECTIVE=local_kl
    CHECKPOINT=${ODE_NODE_STAGE:+$ODE_NODE_STAGE/student.pt}
    CHECKPOINT=${CHECKPOINT:-$ROOT/run_rollkl10k1a_strict1/action_ode_step0000500.pt}
    OUTPUT=$ROOT/eval_step500_kl/fleet30s/$MODEL_ID
    ;;
  pointwise_mse)
    MODEL_ID=ours_mse4rung
    OBJECTIVE=pointwise_mse
    CHECKPOINT=${ODE_NODE_STAGE:+$ODE_NODE_STAGE/student.pt}
    CHECKPOINT=${CHECKPOINT:-$ROOT/run_roll10k1a_strict1/action_ode_step0000500.pt}
    OUTPUT=$ROOT/eval_step500_mse/fleet30s/$MODEL_ID
    ;;
  *) echo "bad arm $ARM" >&2; exit 2 ;;
esac

for file in "$PY" "$PANEL" "$SOURCE" "$BUNDLES" "$TEACHER" "$CONFIG" "$CHECKPOINT"; do
  test -s "$file" || { echo "missing runtime input: $file" >&2; exit 1; }
done
test -d "$ASSETS/Wan2.1-T2V-1.3B"

export PYTHONPATH="$RUNTIME/python_packages:$CODE:$CODE/action-forcing"
export PATH="$(dirname "$PY"):$PATH"
export HF_HOME=$RUNTIME/hf_cache
export TORCH_HOME=$RUNTIME/torch_home
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export EVAL_SPAN_MATCH_TRAINING=1
export WORLD_SIZE=1 RANK=0 LOCAL_RANK=0
unset ODE_ACTION_CFG ODE_EMDHEAD ODE_EMDREMAP ODE_EMDREMAP_ASENS
unset ODE_FLOW_DET ODE_FLOW_REC ODE_FLOW_SEED ODE_GEXCL ODE_GEXCL_R0
unset ODE_KLTS_CKPT ODE_KLTS_FIXED ODE_REPNUDGE_ETA ODE_SAMPLER
unset ODE_SL_KMU ODE_SL_KSTD ODE_STAT_LOCK ODE_VRFM ODE_VRFM_ZDIM
unset AF_SNAPSHOT_STEPS AF_EVAL_STEPS

exec "$PY" "$CODE/grids/eval/ode_panel32_runner.py" \
  --panel-manifest "$PANEL" \
  --source-provenance "$SOURCE" \
  --bundle-index "$BUNDLES" \
  --checkpoint "$CHECKPOINT" \
  --teacher-checkpoint "$TEACHER" \
  --config "$CONFIG" \
  --wan-model-root "$ASSETS" \
  --output "$OUTPUT" \
  --model-id "$MODEL_ID" \
  --objective "$OBJECTIVE" \
  --action "$ACTION" \
  --shard-count 32 \
  --shard-index "$SHARD_INDEX"
