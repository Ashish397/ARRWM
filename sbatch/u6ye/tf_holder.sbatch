#!/bin/bash
# TF-ablation node holder. Submit MANY of these the moment the cluster is up.
#
#   sbatch --array=0-31 sbatch/u6ye/tf_holder.sbatch
#
# A holder allocates one node and then IDLES, polling $TF_CTRL/command.sh. It
# does not need to know what work it will do: whatever command.sh contains at
# the time is what every holder runs. Swap that file and the whole fleet
# switches within one poll interval, with no requeue and no place lost in the
# queue.
#
# RULES (they exist because the queue will be long):
#   * NEVER scancel a holder. To stop the fleet: touch $TF_CTRL/STOP.
#   * To get an interactive shell INSIDE a running holder, for smoke-testing
#     and fixing in place:
#         srun --overlap --jobid=<holder jobid> --pty bash
#     WARNING: on this cluster an --overlap step does NOT see all four GPUs
#     (the batch shell sees 4, overlap steps see 3). Pick the ordinal from
#     nvidia-smi, and do not smoke on a GPU a live recorder already owns.
#   * A failing command does NOT kill the holder. It logs, and the holder
#     keeps the allocation and keeps polling.
#SBATCH --job-name=tf-hold
# NOTE: #SBATCH lines cannot read tf_env.sh. If the project is not u6ye,
# change these two lines AND TF_PROJECT in tf_env.sh.
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --mem=240G
# 12 h matches every other holder in this tree and backfills far better on a
# swamped queue than a 24 h array. Re-submit a second wave rather than
# asking for longer.
#SBATCH --time=12:00:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/tf_ablation/logs/tf-hold_%A_%a.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/tf_ablation/logs/tf-hold_%A_%a.err

set -uo pipefail
# Absolute default: $SLURM_SUBMIT_DIR only works when submitted from the repo
# root, and getting it wrong releases the node within seconds.
HERE=${TF_SCRIPTS:-/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM/sbatch/u6ye}
export TF_SCRIPTS="$HERE"
source "$HERE/tf_env.sh" || { echo "FATAL: cannot source $HERE/tf_env.sh"; exit 1; }

mkdir -p "$TF_CTRL" "$TF_RUN" "$TF_LOG"
exec >>"$TF_LOG/holder_${SLURM_JOB_ID}.log" 2>&1
echo "[holder $SLURM_JOB_ID] up on $(hostname) at $(date -Is)"
echo "[holder $SLURM_JOB_ID] ctrl=$TF_CTRL  attach: srun --overlap --jobid=$SLURM_JOB_ID --pty bash"
exec bash "$HERE/tf_holder_loop.sh"
