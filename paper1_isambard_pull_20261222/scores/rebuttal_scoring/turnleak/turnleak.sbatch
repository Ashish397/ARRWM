#!/bin/bash
#SBATCH --job-name=rb-turnleak
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=01:30:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/turnleak/logs/%x_%j.out
# Turn-leak probe: one factor at a time (resolution/fps, visibility, flow vs CoTracker, re-seeding, speed). Self-terminates.
set -u
source /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/code_sh/score_common.sh
T=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/turnleak; mkdir -p $T/out
export TL_VIDEOS=$T TL_OUT=$T/out TL_BASIS=/scratch/u6ye/as1748.u6ye/ARRWM/code_release/preprocessing/checkpoints/pca_basis.pt OMP_NUM_THREADS=16
nvidia-smi -L
g=0; for m in ours yume worldcam matrixgame; do
  CUDA_VISIBLE_DEVICES=$g TL_MODELS=$m $PY $T/turn_leak_probe.py > $T/logs/$m.log 2>&1 & g=$((g+1)); done
wait; echo "TL_ALL_DONE $(date -u)"; wc -l $T/out/*.csv; tail -n 2 $T/logs/*.log
