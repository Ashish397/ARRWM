#!/bin/bash
#SBATCH --job-name=p64-gen-mg3
#SBATCH --time=00:55:00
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
O=$G/mg3_${MG3_VAE_SEL:-mg_lightvae_v2}; mkdir -p $O
T=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_turnmatch; BB=/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal
CAPT="a first-person view from a small delivery robot on a sidewalk in a residential street, houses and parked cars, daytime, clear weather."
for g in 0 1 2 3; do ( for k in $(seq $g 4 $((n-1))); do c=${CTX[$k]}; i=${IDX[$k]}; [ -s $O/mg3_${c}_S.mp4 ] && continue; mkdir -p $O/$c
    ( export TMPDIR=/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16; cd $T/code/Matrix-Game-3 && CUDA_VISIBLE_DEVICES=$g HF_HOME=$BB/matrixgame3/hf_home PYTHONNOUSERSITE=1 \
      PILOT_CTX=$c PILOT_MG3_RUNNER=$T/code/matrixgame3_runner.py PILOT_MG3_CAM_L=0.040 PILOT_MG3_CAM_R=0.030 MG3_VAE=${MG3_VAE_SEL:-mg_lightvae_v2} \
      MG3_VENDOR_ROOT=$T/code/Matrix-Game-3 MG3_CKPT_DIR=$BB/matrixgame3/weights/Matrix-Game-3.0 MG3_OUT=$O/$c MG3_WINDOWS=$i MG3_DIRS=F MG3_ITERS=26 \
      MG3_SEED_FMT="$G/seeds/seed65_r{wi:02d}.png" MG3_PROMPT="$CAPT" PYTHONPATH=$G/code $BB/matrixgame3/venv/bin/python -u $G/code/mg3_pilot.py ) > $L/mg3_$c.log 2>&1
    f=$(ls $O/$c/matrixgame3_r$(printf %02d $i)_F.mp4 2>/dev/null); [ -n "$f" ] && cp $f $O/mg3_${c}_S.mp4
    echo "mg3 $c gpu$g $(date -u +%H:%M:%S) $(grep -o '"steady_state_rtf": [0-9.]*' $L/mg3_$c.log | tail -1) $([ -s $O/mg3_${c}_S.mp4 ] && echo OK || echo FAIL)"; done ) & done; wait
echo "ALL_DONE $(date -Is) videos=$(ls $O/mg3_*_S.mp4 2>/dev/null | wc -l)"
