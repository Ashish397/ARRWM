#!/bin/bash
# Queue-friendly form of the step-500 panel run: one full four-GPU node per
# array element. Eight elements cover an action's 32 context shards.
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=ode500-p32n
#SBATCH --array=0-71%48
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=01:30:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/%x_%A_%a.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/%x_%A_%a.err

set -euo pipefail
: "${ARM:?submit with --export=ALL,ARM=local_kl or pointwise_mse}"

ACTIONS=(F FR R BR B BL L FL N)
ACTION_INDEX=$((SLURM_ARRAY_TASK_ID / 8))
ACTION=${ACTIONS[$ACTION_INDEX]}
NODE_SHARD=$((SLURM_ARRAY_TASK_ID % 8))
ODE_SHARD_BASE=$((NODE_SHARD * 4))
ROOT=/projects/u6ye/u6qf/ode14e_straggler
WORKER=$ROOT/runtime/ARRWM/sbatch/u6ye/ode_step500_panel32_worker.sh
STAGER=$ROOT/runtime/ARRWM/sbatch/u6ye/ode_step500_stage_node.sh

case "$ARM" in
  local_kl)
    MODEL_ID=ours_kl4rung
    OUTPUT=$ROOT/eval_step500_kl/fleet30s/$MODEL_ID
    MARKERS=$ROOT/eval_step500_kl/shard_markers
    ;;
  pointwise_mse)
    MODEL_ID=ours_mse4rung
    OUTPUT=$ROOT/eval_step500_mse/fleet30s/$MODEL_ID
    MARKERS=$ROOT/eval_step500_mse/shard_markers
    ;;
  *) echo "bad arm $ARM" >&2; exit 2 ;;
esac

mkdir -p "$OUTPUT" "$MARKERS"
echo "ODE500_START arm=$ARM action=$ACTION node_shard=$NODE_SHARD base=$ODE_SHARD_BASE job=$SLURM_JOB_ID $(date -Is)"

export ARM ACTION ODE_SHARD_BASE ODE_NODE_STAGE=/tmp/arrwm_ode500_${SLURM_JOB_ID}
cleanup_node_stage() {
  case "$ODE_NODE_STAGE" in
    /tmp/arrwm_ode500_*)
      [ ! -e "$ODE_NODE_STAGE" ] || find "$ODE_NODE_STAGE" -xdev -depth -delete
      ;;
    *)
      echo "refusing to clean unexpected node stage: $ODE_NODE_STAGE" >&2
      ;;
  esac
}
trap cleanup_node_stage EXIT
srun --nodes=1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task=1 \
  --gpu-bind=single:1 "$STAGER"
srun --kill-on-bad-exit=1 --gpu-bind=single:1 "$WORKER"

# Each element owns four disjoint context shards. The runner's success and
# sidecar checks are authoritative; this marker makes completion auditable.
printf 'arm=%s\naction=%s\nnode_shard=%s\nshard_base=%s\njob_id=%s\ncompleted=%s\n' \
  "$ARM" "$ACTION" "$NODE_SHARD" "$ODE_SHARD_BASE" "$SLURM_JOB_ID" "$(date -Is)" \
  >"$MARKERS/${ACTION}.node${NODE_SHARD}.COMPLETE"
echo "ODE500_COMPLETE arm=$ARM action=$ACTION node_shard=$NODE_SHARD $(date -Is)"
