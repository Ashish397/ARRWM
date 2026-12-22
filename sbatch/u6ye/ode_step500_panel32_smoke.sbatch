#!/bin/bash
# Two-GPU u6ye smoke: the first locked context/action for both step-500 arms.
# Outputs use the final IDs/roots, so the full arrays resume them verbatim.
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=ode500-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=00:35:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/%x_%j.err

set -euo pipefail
ROOT=/projects/u6ye/u6qf/ode14e_straggler
WORKER=$ROOT/runtime/ARRWM/sbatch/u6ye/ode_step500_panel32_worker.sh
export ACTION=F

echo "ODE500_SMOKE_START job=$SLURM_JOB_ID $(date -Is)"
srun --exclusive --nodes=1 --ntasks=1 --gpus-per-task=1 --gpu-bind=single:1 \
  env ARM=local_kl ACTION="$ACTION" "$WORKER" &
pid_kl=$!
srun --exclusive --nodes=1 --ntasks=1 --gpus-per-task=1 --gpu-bind=single:1 \
  env ARM=pointwise_mse ACTION="$ACTION" "$WORKER" &
pid_mse=$!

failed=0
wait "$pid_kl" || failed=1
wait "$pid_mse" || failed=1
test "$failed" -eq 0

test -s "$ROOT/eval_step500_kl/fleet30s/ours_kl4rung/ours_kl4rung_frodobots-u31_F.mp4"
test -s "$ROOT/eval_step500_kl/fleet30s/ours_kl4rung/ours_kl4rung_frodobots-u31_F.mp4.json"
test -s "$ROOT/eval_step500_mse/fleet30s/ours_mse4rung/ours_mse4rung_frodobots-u31_F.mp4"
test -s "$ROOT/eval_step500_mse/fleet30s/ours_mse4rung/ours_mse4rung_frodobots-u31_F.mp4.json"
echo "ODE500_SMOKE_COMPLETE job=$SLURM_JOB_ID $(date -Is)"
