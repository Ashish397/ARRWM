#!/bin/bash
# Dec-08 offline CARN pre-training on the G3W (GAN 4x, step 400) matched 3- vs 2-real-seed-chunk pairs (out/g1/pairs400_g3w,
# 32 contexts x 4 seeds, chunks 3-14). Analysis only, 1 node, 4 configs in parallel (one per GPU). 8 contexts held out
# entirely (the graft eval and the videos are read on them), 6 other contexts are the validation set for model selection.
# Uses a private copy of the new model/forward_noiser.py (spatial StatsCARN); the shared code tree is not touched.
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-carnoff
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM OMP_NUM_THREADS=16
export CARN_FN_PATH=$A/code/carnv3/forward_noiser.py
cd $A/code; J=$SLURM_JOB_ID; O=$A/out/carnoff_dec08_j$J; mkdir -p $O
say() { echo "[TN-CARNOFF $(date -u +%FT%TZ) j$J] $*"; }
HOLD="frodobots-a20 spatialvid-sample13 frodobots-m89 spatialvid-sample04 frodobots-u04 sekai-walk-03 ego4d-fe3d59ac sekai-krakow"
VAL="frodobots-m30 spatialvid-sample18 ego4d-a07fc4f3 sekai-walk-05 frodobots-b36 spatialvid-sample20"
say "start node=${SLURM_JOB_NODELIST:-?}"
declare -a CFG=(
  "spatial_h256  --grid 4x6  --hidden 256 --lr 3e-4 --weight-decay 1e-2 --iters 3000"
  "spatial_h64   --grid 4x6  --hidden 64  --lr 3e-4 --weight-decay 1e-1 --iters 3000"
  "global_h256   --grid none --hidden 256 --lr 3e-4 --weight-decay 1e-2 --iters 3000"
  "spatial_h256_lr1e3 --grid 4x6 --hidden 256 --lr 1e-3 --weight-decay 1e-2 --iters 3000"
)
pids=(); g=0
for c in "${CFG[@]}"; do
  set -- $c; name=$1; shift
  ( CUDA_VISIBLE_DEVICES=$g $PY train_carn_offline.py --pairs $A/out/g1/pairs400_g3w --out $O/G_$name.pt \
      --holdout $HOLD --val-contexts $VAL "$@" 2>&1 | grep --line-buffered -E "^\[carn-off\]|Error|Traceback" \
      | sed -u "s/^/[$name] /" ) &
  pids+=($!); g=$((g + 1))
done
for p in "${pids[@]}"; do wait $p; done
ls -la $O
say "ALL DONE"
