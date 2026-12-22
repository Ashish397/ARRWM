#!/bin/bash
#SBATCH --job-name=p64-gen-lingbot
#SBATCH --time=00:50:00
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gpus-per-node=4
#SBATCH --output=/projects/u6ye/as1748.u6ye/panel64_calib_dec20/logs/%x_%j.out
# Panel-64 framework A (random held commands, 60 s) on the 32 existing contexts (sekai-seoul replaces sekai-walk-05), final matched settings.
# usage: sbatch <this> NPART PART  -> contexts with index % NPART == PART, spread over the 4 GPUs. Inference only; writes only under panel64_calib_dec20/gen32.
set -u
NPART=${1:-1}; PART=${2:-0}
R=/projects/u6ye/as1748.u6ye/panel64_calib_dec20; G=$R/gen32; L=$R/logs/run_$SLURM_JOB_ID; mkdir -p $L
declare -a IDX CTX; n=0; while read i c; do if [ $((i % NPART)) -eq $PART ]; then IDX[$n]=$i; CTX[$n]=$c; n=$((n+1)); fi; done < $G/code/contexts32.txt
echo "START $(date -Is) part $PART/$NPART contexts $n: ${CTX[*]}"; nvidia-smi -L | head -4
O=$G/lingbot; mkdir -p $O
BB=/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal
set +u; source $BB/lingbot/code/lb_common.sh; set -u
echo "caption: $CAP"
for g in 0 1 2 3; do ( for k in $(seq $g 4 $((n-1))); do c=${CTX[$k]}; [ -s $O/lingbot_${c}_S.mp4 ] && continue
    ( cd $B/code/lingbot-world-v2 && CUDA_VISIBLE_DEVICES=$g AF_ROOT=$ARR EVAL_REAL_FRAME=32 LB_WINDOWS=$c LB_DIRS=S LB_OUT=$O LB_SEED_DIR=$G/seeds LB_FRAMES=973 \
      LB_CAP="$CAP" LB_OFFLOAD=0 LB_CKPT=$V2CKPT LB_ASSETS=$V1CKPT PILOT_LB_STEPR_L=0.60 PILOT_LB_STEPR_R=1.20 $PY $G/code/launch.py lingbot $ARR/code_release/baselines/lingbot_runner.py ) > $L/lingbot_$c.log 2>&1
    echo "lingbot $c gpu$g $(date -u +%H:%M:%S) $(tail -1 $L/lingbot_$c.log | cut -c1-80)"; done ) & done; wait
echo "ALL_DONE $(date -Is) videos=$(ls $O/*.mp4 2>/dev/null | wc -l)"
