#!/bin/bash
# EIGHT-NODE fallback holder. Submit two of these:
#   sbatch -J tf-hold8-mse sbatch/u6ye/tf_holder8.sbatch
#   sbatch -J tf-hold8-kl  sbatch/u6ye/tf_holder8.sbatch
#
# WHY THIS EXISTS. The primary fleet trains each arm across EIGHT separate
# single-node holders joined by a c10d rendezvous over TCP. That works here
# (verified: 32 contiguous ranks per arm), but it depends on compute nodes in
# different Slurm jobs being able to reach each other. These holders remove that
# dependency: one allocation owns all 8 nodes, so `srun torchrun` forms the
# process group inside a single job the way sbatch/train_arm10k.sbatch does.
#
# They poll their OWN control dir (tf_ablation/ctrl8) so posting work to the
# primary fleet never drives them, and vice versa.
#
# NOTE: #SBATCH lines cannot read tf_env.sh. If the project is not u6ye,
# change these two lines AND TF_PROJECT in tf_env.sh.
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tf-hold8
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/tf_ablation/logs/tf-hold8_%j.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/tf_ablation/logs/tf-hold8_%j.err

set -uo pipefail
HERE=${TF_SCRIPTS:-/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM/sbatch/u6ye}
export TF_SCRIPTS="$HERE"
export TF_CTRL_NAME=ctrl8          # <-- its own control dir
source "$HERE/tf_env.sh" || { echo "FATAL: cannot source $HERE/tf_env.sh"; exit 1; }

mkdir -p "$TF_CTRL" "$TF_RUN" "$TF_LOG" "$TF_CTRL/claims"
exec >>"$TF_LOG/holder8_${SLURM_JOB_ID}.log" 2>&1
echo "[holder8 $SLURM_JOB_ID] up on $SLURM_NNODES nodes: $SLURM_JOB_NODELIST at $(date -Is)"
echo "[holder8 $SLURM_JOB_ID] ctrl=$TF_CTRL"
exec bash "$HERE/tf_holder_loop.sh"
