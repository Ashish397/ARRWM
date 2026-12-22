#!/bin/bash
# Run four dynamic Panel32 generation workers on one allocated holder node.
set -uo pipefail

ROOT=/projects/u6ye/u6qf/ode14e_straggler
CODE=$ROOT/runtime/ARRWM
STAGER=$CODE/sbatch/u6ye/tf_step500_eval_stage_node.sh
WORKER=$CODE/sbatch/u6ye/tf_step500_eval_claim_worker.sh
: "${SLURM_JOB_ID:?must run inside a holder allocation}"
export TF_EVAL_NODE_STAGE=/tmp/arrwm_tf500eval_${SLURM_JOB_ID}

cleanup_stage() {
  case "$TF_EVAL_NODE_STAGE" in
    /tmp/arrwm_tf500eval_*)
      [ ! -e "$TF_EVAL_NODE_STAGE" ] || find "$TF_EVAL_NODE_STAGE" -xdev -depth -delete
      ;;
    *) echo "refusing to clean unexpected stage: $TF_EVAL_NODE_STAGE" >&2 ;;
  esac
}
trap cleanup_stage EXIT

bash "$STAGER" || exit 1
test -f "$TF_EVAL_NODE_STAGE/READY" || exit 1

pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu bash "$WORKER" &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"

