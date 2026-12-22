#!/bin/bash
#SBATCH --job-name=rb-score-abot1g
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=230G
#SBATCH --time=02:30:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/logs/%x_%j.out
# GPU instruments for ABot-World-0 (abot): directional (Qwen3-VL geometry, DINO style, RT-DETR conjuration,
# CoTracker-PCA + SIFT head-to-head) and no-op (stationary CoTracker-PCA, signs, conjuration, geometry).
# Same instruments and settings as rb_score_main / rb_score_stat. Self-terminates.
set -u
source /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/code_sh/score_common.sh
O=$R/out/abot1g; L=$R/logs/abot_$SLURM_JOB_ID; mkdir -p $O $L
mkidx abot $O/idx_abot.csv
nvidia-smi -L
vlm 0 abot $O/vlm_abot.csv > $L/vlm.log 2>&1 &
( style 0 $O/idx_abot.csv $O/style_abot.csv > $L/style.log 2>&1; popin 0 $O/idx_abot.csv abot $O/popin_abot > $L/popin.log 2>&1 ) &
for k in 0 1 2 3 4 5; do W=$(seq -s, $k 6 31); h2h 0 abot $W $O/h2h_abot_s$k.csv > $L/h2h_$k.log 2>&1 & done
# no-op (stationary) on GPU3, inputs $R/stationary_abot/abot_rNN.mp4
S=$R/stat_code; D=$R/stationary_abot; OS=$O/stat; mkdir -p $OS
( cd $S && export ST_DIR=$D CUDA_VISIBLE_DEVICES=0
  ST_CK=$S/ss_vae_8free.pt ST_OUT=$OS/stationary_cotracker_pca.csv $PY stationary_cotracker_pca.py > $L/st_pca.log 2>&1
  ST_OUT=$OS/stationary_signs.csv $PY stationary_signs.py > $L/st_signs.log 2>&1
  ST_OUT=$OS/popin_stationary $PY popin_stationary.py --backend rtdetr --dir $D > $L/st_popin.log 2>&1
  ST_OUT=$OS/stat_geom.csv ST_MODELS=abot $PY stat_geom.py > $L/st_geom.log 2>&1 ) &
wait
echo "ABOT_SCORE_DONE $(date -u)"; wc -l $O/*.csv $OS/*.csv; tail -n 2 $L/*.log
