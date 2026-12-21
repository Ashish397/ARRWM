#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-evalset
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-12 run-2 eval set step 1: FrodoBots scene-stratified candidate bundles + faces-review sheets for every candidate
# (incl. the 24 existing Ego4D / Sekai / SpatialVID panel seeds). No model inference.
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export ARRWM_ACTION_ENCODER=pca_raw HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
cd /scratch/u6ye/as1748.u6ye/ARRWM
CUDA_VISIBLE_DEVICES=0 /scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10 $A/code/build_eval_candidates.py $A/out/evalset_dec12 2>&1 | grep -v Warn | tail -80
