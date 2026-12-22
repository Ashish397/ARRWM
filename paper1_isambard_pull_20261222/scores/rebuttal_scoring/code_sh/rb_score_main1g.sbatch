#!/bin/bash
#SBATCH --job-name=rb-score-main1g
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=230G
#SBATCH --time=02:30:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/logs/%x_%j.out
# SAME as rb_score_main.sbatch but on ONE GPU (a 4-GPU node was unavailable for 6+ h). GPU instruments for lingbot2 + matrixgame3 (+24 Matrix-Game-2.0 parity rollouts). Self-terminates.
set -u
source /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/code_sh/score_common.sh
O=$R/out/main1g; L=$R/logs/main1g_$SLURM_JOB_ID; mkdir -p $O $L
mkidx lingbot2 $O/idx_lingbot2.csv; mkidx matrixgame3 $O/idx_matrixgame3.csv; mkidx matrixgame $O/idx_mg2.csv '^r0[0-2]_'
$PY -c "import pandas as pd;pd.concat([pd.read_csv('$O/idx_'+m+'.csv') for m in ('lingbot2','matrixgame3','mg2')]).to_csv('$O/idx_all.csv',index=False)"
nvidia-smi -L
# GPU0/1: Qwen3-VL geometry
( vlm 0 lingbot2 $O/vlm_lingbot2.csv; vlm 0 matrixgame $O/vlm_mg2parity.csv ) > $L/vlm0.log 2>&1 &
( vlm 0 matrixgame3 $O/vlm_matrixgame3.csv > $L/vlm1.log 2>&1
  for k in 0 1 2 3; do W=$(seq -s, $k 4 31); h2h 0 matrixgame3 $W $O/h2h_matrixgame3_s$k.csv > $L/h2h_mg3_$k.log 2>&1 & done; wait ) &   # MG3 CoTracker after the VLM frees memory
# GPU2: DINO style (all), RT-DETR conjuration lingbot2 + MG2 parity, CoTracker/SIFT lingbot2 (4 shards) + MG2 parity
style 0 $O/idx_all.csv $O/style_all.csv > $L/style.log 2>&1 &
popin 0 $O/idx_all.csv lingbot2,matrixgame $O/popin_lb2_mg2 > $L/popin2.log 2>&1 &
for k in 0 1 2; do W=$(seq -s, $k 3 31); h2h 0 lingbot2 $W $O/h2h_lingbot2_s$k.csv > $L/h2h_lb2_$k.log 2>&1 & done
h2h 0 matrixgame 0,1,2 $O/h2h_mg2parity.csv > $L/h2h_mg2.log 2>&1 &
# GPU3: RT-DETR matrixgame3, CoTracker/SIFT matrixgame3 (6 shards)
popin 0 $O/idx_all.csv matrixgame3 $O/popin_mg3 > $L/popin3.log 2>&1 &
wait
echo "MAIN_DONE $(date -u)"; wc -l $O/*.csv; ls $O/popin_*/popin_fleet_all.csv
