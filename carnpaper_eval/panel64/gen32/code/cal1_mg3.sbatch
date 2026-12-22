#!/bin/bash
#SBATCH --job-name=p64-cal-mg3
#SBATCH --time=00:45:00
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gpus=1
#SBATCH --output=/projects/u6ye/as1748.u6ye/panel64_calib_dec20/logs/%x_%j.out
# Matrix-Game 3.0 turn calibration in the 5090 configuration (light VAE) with paper 1's caption: 6-s held commands, four pilot contexts.
# usage: sbatch cal1_mg3.sbatch <L|R> <step> [step...]
set -u
SIDE=$1; shift
R=/projects/u6ye/as1748.u6ye/panel64_calib_dec20; G=$R/gen32; L=$R/logs/run_$SLURM_JOB_ID; mkdir -p $L
T=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_turnmatch; BB=/projects/u6ye/as1748.u6ye/rebuttal/baselines_rebuttal
CAPT="a first-person view from a small delivery robot on a sidewalk in a residential street, houses and parked cars, daytime, clear weather."
[ $SIDE = L ] && DIRS="L FL" || DIRS="R FR"
echo "START $(date -Is) side $SIDE steps $*"; nvidia-smi -L | head -2
for step in "$@"; do for d in $DIRS; do while read i c; do case $c in ego4d-fe3d59ac|frodobots-u31|sekai-walk-02|spatialvid-sample13) ;; *) continue;; esac
  O=$G/mg3_calib/${d}_$step; mkdir -p $O/$c; [ -s $O/mg3_${c}_S.mp4 ] && continue
  ( export TMPDIR=/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16; cd $T/code/Matrix-Game-3 && HF_HOME=$BB/matrixgame3/hf_home PYTHONNOUSERSITE=1 \
    PILOT_CTX=$c PILOT_CONST_CMD=$d PILOT_MG3_RUNNER=$T/code/matrixgame3_runner.py PILOT_MG3_CAM_L=$step PILOT_MG3_CAM_R=$step MG3_VAE=mg_lightvae_v2 \
    MG3_VENDOR_ROOT=$T/code/Matrix-Game-3 MG3_CKPT_DIR=$BB/matrixgame3/weights/Matrix-Game-3.0 MG3_OUT=$O/$c MG3_WINDOWS=$i MG3_DIRS=F MG3_ITERS=3 \
    MG3_SEED_FMT="$G/seeds/seed65_r{wi:02d}.png" MG3_PROMPT="$CAPT" PYTHONPATH=$G/code $BB/matrixgame3/venv/bin/python -u $G/code/mg3_pilot.py ) > $L/mg3_${d}_${step}_$c.log 2>&1
  f=$(ls $O/$c/matrixgame3_r$(printf %02d $i)_F.mp4 2>/dev/null); [ -n "$f" ] && cp $f $O/mg3_${c}_S.mp4
  echo "$d $step $c $(date -u +%H:%M:%S) $([ -s $O/mg3_${c}_S.mp4 ] && echo OK || echo FAIL)"
done < $G/code/contexts32.txt; done; done
echo "ALL_DONE $(date -Is)"
