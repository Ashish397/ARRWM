#!/bin/bash
#SBATCH --job-name=minwm-30s
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/u6ex/as1748.u6ex/ARRWM/logs/%x_%j.out
#SBATCH --error=/scratch/u6ex/as1748.u6ex/ARRWM/logs/%x_%j.err
set -e -o pipefail
cd /scratch/u6ex/as1748.u6ex/ARRWM/third_party/minWM
source /scratch/u6ex/as1748.u6ex/miniforge3/bin/activate; conda activate arrwm
export HF_HOME=/scratch/u6ex/as1748.u6ex/frodobots/hf_cache TMPDIR=/tmp
# 121 latents = 481 frames @16fps = 30.06s
export MW_NUMLAT=121 MW_STEPT=0.32 MW_STEPR=3.0 MW_WINDOWS="8" MW_DIRS="F:R" MW_TAG="_30s"
export MW_OUT=/scratch/u6ex/as1748.u6ex/ARRWM/logs/eval_final/minwm_30s
python minwm_runner.py
echo "MINWM-30S done $(date)"
