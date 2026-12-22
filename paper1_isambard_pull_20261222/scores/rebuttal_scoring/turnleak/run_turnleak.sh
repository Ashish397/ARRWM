#!/bin/bash
# Run inside the dream4 hold job: srun --jobid=7788455 --overlap ... bash run_turnleak.sh  (GPU3 only)
set -u
source /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/code_sh/score_common.sh
T=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/turnleak; mkdir -p $T/out $T/logs
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=8 TL_CV_THREADS=8 TL_VIDEOS=$T TL_OUT=$T/out \
  TL_BASIS=/scratch/u6ye/as1748.u6ye/ARRWM/code_release/preprocessing/checkpoints/pca_basis.pt
for m in yume worldcam ours matrixgame; do TL_MODELS=$m nice -n 10 $PY $T/turn_leak_probe.py > $T/logs/$m.log 2>&1; done
echo "TL_ALL_DONE $(date -u)" >> $T/logs/done.txt
