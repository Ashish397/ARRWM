#!/bin/bash
#SBATCH --job-name=rb-score-lb1
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=01:30:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/logs/%x_%j.out
# All instruments for LingBot-World v1 (lingbot1). Submitted with --dependency=afterany:<lb-panelA>, so it only
# starts once the generation node is released (keeps the session at <=2 nodes). Self-terminates.
set -u
source /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/code_sh/score_common.sh
O=$R/out/lb1; L=$R/logs/lb1_$SLURM_JOB_ID; mkdir -p $O $L
ls $R/data/baselines/A_lingbot1/*.mp4 | wc -l
mkidx lingbot1 $O/idx_lingbot1.csv
half() { for w in $(seq -w $1 $2); do for d in F FR R BR B BL L FL; do echo -n "r${w}_$d "; done; done; }
(cd $Q && CUDA_VISIBLE_DEVICES=0 AF_VLM_MODELS=lingbot1 AF_VLM_OUT=$O/vlm_lingbot1_a.csv $PY vlm_external.py $(half 0 15)) > $L/vlm0.log 2>&1 &
(cd $Q && CUDA_VISIBLE_DEVICES=1 AF_VLM_MODELS=lingbot1 AF_VLM_OUT=$O/vlm_lingbot1_b.csv $PY vlm_external.py $(half 16 31)) > $L/vlm1.log 2>&1 &
style 2 $O/idx_lingbot1.csv $O/style_lingbot1.csv > $L/style.log 2>&1 &
popin 2 $O/idx_lingbot1.csv lingbot1 $O/popin_lb1 > $L/popin.log 2>&1 &
for k in 0 1 2 3 4 5; do W=$(seq -s, $k 6 31); h2h 3 lingbot1 $W $O/h2h_lingbot1_s$k.csv > $L/h2h_$k.log 2>&1 & done
NB_PACK=$R/data/reloc_reference_pack_3000.npz $PY $R/code_sh/newbase_cpu.py lingbot1 1 $R/data/baselines/A_lingbot1 $O/cpu_lingbot1.csv > $L/cpu.log 2>&1 &
wait
echo "LB1_DONE $(date -u)"; wc -l $O/*.csv
