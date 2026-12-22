#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=kl1a-roll
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/dmd_kl1a_2x2/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/dmd_kl1a_2x2/slurm/%x_%j.err
set -euo pipefail
: "${DMD_ARM:?submit with DMD_ARM}"
: "${DMD_STATIONARY_JOB:?submit with matching stationary job id}"
mkdir -p /projects/u6ye/u6qf/ode14e_straggler/dmd_kl1a_2x2/slurm
export DMD_PHASE=rolling
exec /projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM/sbatch/u6ye/dmd_kl1a_2x2_run.sh

