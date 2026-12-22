#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-v1-teacher
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# 2026-12-10 V1: paper-2 teacher query vs paper 1's own causal model on identical inputs (tests/v1_teacher_equivalence.py)
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_explore_env.sh
cd "$DMD_CODE"
export PYTHONPATH=$DMD_CODE TMPDIR=/tmp CUDA_VISIBLE_DEVICES=0
$DMD_PY tests/v1_teacher_equivalence.py --ckpt /scratch/u6ye/as1748.u6ye/ARRWM/logs/v14e_pca8_raw/causal_lora_step0005000.pt --device cuda 2>&1 | grep -v Warn
echo "[V1] DONE rc=$?"
