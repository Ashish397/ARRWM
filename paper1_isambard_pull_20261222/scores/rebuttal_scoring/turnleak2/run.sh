#!/bin/bash
# Small turn-leak probe on GPU3 of the dream4 node (8 face-free contexts; diagonals + pure turns).
set -u
source /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/code_sh/score_common.sh
T=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/turnleak2; mkdir -p $T/out $T/logs
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=8 TL_CV_THREADS=8 TL_VIDEOS=$T TL_OUT=$T/out TL_EXTRA=0 \
  TL_BASIS=/scratch/u6ye/as1748.u6ye/ARRWM/code_release/preprocessing/checkpoints/pca_basis.pt
for m in worldcam yume ours; do TL_MODELS=$m nice -n 10 $PY $T/turn_leak_probe.py > $T/logs/$m.log 2>&1; done
echo "TL_ALL_DONE $(date -u)" >> $T/logs/done.txt
