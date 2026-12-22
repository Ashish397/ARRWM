#!/bin/bash
#SBATCH --job-name=p64-gen-dreamx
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
O=$G/dreamx; mkdir -p $O
SC=/scratch/u6ye/as1748.u6ye; A=$SC/ARRWM; S=/projects/u6ye/as1748.u6ye/u6qf_copy/aligned32_stage; PY=$SC/miniforge3/envs/arrwm/bin/python
export PATH=$SC/miniforge3/envs/arrwm/bin:$PATH AF_ROOT=$A HF_HOME=$SC/frodobots/hf_cache EVAL_REAL_FRAME=32
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MALLOC_ARENA_MAX=2 TMPDIR=/tmp PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16
export DX_ROT_SPEED_L=1.0 DX_ROT_SPEED_R=0.9
for g in 0 1 2 3; do w=""; for k in $(seq $g 4 $((n-1))); do w="$w${w:+,}${CTX[$k]}"; done
  ( cd $S/DreamX-World && CUDA_VISIBLE_DEVICES=$g DX_WINDOWS="$w" DX_OUT=$O DX_SEED_DIR=$G/seeds DX_NLAT=243 \
      DX_CAP="A first-person view of an outdoor environment." $PY $G/code/dreamx_pilot.py ) > $L/dreamx_g$g.log 2>&1 &
done; wait
for g in 0 1 2 3; do tail -1 $L/dreamx_g$g.log | cut -c1-200; done
echo "ALL_DONE $(date -Is) videos=$(ls $O/*.mp4 2>/dev/null | wc -l)"
