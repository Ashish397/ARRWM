#!/bin/bash
# Post to both holder controllers. Every physical node launches four GPU
# workers against one shared resumable generation queue.
set -uo pipefail

HERE=${TF_SCRIPTS:-/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM/sbatch/u6ye}
source "$HERE/tf_env.sh" || exit 1
ROOT=/projects/u6ye/u6qf/ode14e_straggler
OUT=$ROOT/tf_ablation/eval_step500
CLAIMS=$OUT/generation_claims
DRIVER=$HERE/tf_step500_eval_node_driver.sh
mkdir -p "$CLAIMS" "$OUT/logs"

# Claims are never swept automatically here.  Every holder executes this same
# command at a slightly different time, so a late holder cannot distinguish an
# abandoned empty claim directory from a live worker's freshly acquired one.
# Interrupted claims are released explicitly only after all workers from the
# previous pass have stopped; completed markers and media remain resumable.

nodes=${SLURM_NNODES:-1}
echo "TF500_HOLDER_START job=${SLURM_JOB_ID:-?} nodes=$nodes $(date -Is)"
srun --kill-on-bad-exit=0 --nodes="$nodes" --ntasks="$nodes" \
  --ntasks-per-node=1 --cpus-per-task=64 bash "$DRIVER"
rc=$?
done_count=$(find "$CLAIMS" -maxdepth 1 -type f -name '*.done' -size +0c | wc -l)
fail_count=$(find "$CLAIMS" -maxdepth 1 -type f -name '*.fail' -size +0c | wc -l)
echo "TF500_HOLDER_END job=${SLURM_JOB_ID:-?} rc=$rc done=$done_count/576 failures=$fail_count $(date -Is)"
exit "$rc"
