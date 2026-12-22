#!/bin/bash
#SBATCH --job-name=rb-score-stat
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:30:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/logs/%x_%j.out
# Stationary (no-op) GPU instruments for lingbot2 + matrixgame3, with pca8 / minwm / real as parity anchors.
# Inputs: /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/stationary/<model>_rNN.mp4. Self-terminates.
set -u
source /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/code_sh/score_common.sh
S=$R/stat_code; D=$R/stationary; O=$R/out/stat; L=$R/logs/stat_$SLURM_JOB_ID; mkdir -p $O $L
export ST_DIR=$D CUDA_VISIBLE_DEVICES=0
cd $S
( ST_CK=$S/ss_vae_8free.pt ST_OUT=$O/stationary_cotracker_pca.csv $PY stationary_cotracker_pca.py > $L/pca.log 2>&1
  ST_OUT=$O/stationary_signs.csv $PY stationary_signs.py > $L/signs.log 2>&1 ) &
( ST_OUT=$O/popin_stationary $PY popin_stationary.py --backend rtdetr --dir $D > $L/popin.log 2>&1
  ST_OUT=$O/stat_geom.csv ST_MODELS=lingbot2,matrixgame3,pca8,minwm $PY stat_geom.py > $L/geom.log 2>&1 ) &
wait
echo "STAT_DONE $(date -u)"; wc -l $O/*.csv $O/popin_stationary/*.csv; tail -n 2 $L/*.log
