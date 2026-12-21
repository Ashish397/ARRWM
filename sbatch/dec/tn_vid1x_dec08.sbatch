#!/bin/bash
# Dec-08 single-panel 60 s videos of G3 (GAN 1x, rolling step 400) for the user to see what CARN must fix (analysis only, 1 node).
# Contexts face-checked before anything is shown (frodobots-a20, frodobots-m89, spatialvid-sample13 checked earlier; 2 candidates).
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-vid1x
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
PY=$E/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache OMP_NUM_THREADS=16
cd $A/code; J=$SLURM_JOB_ID; L=$A/out/long; O=$A/out/vid1x_dec08_j$J; mkdir -p $O
say() { echo "[TN-VID $(date -u +%FT%TZ) j$J] $*"; }
say "start node=${SLURM_JOB_NODELIST:-?}"
pids=(); g=0
for c in frodobots-a20 frodobots-m89 spatialvid-sample13 spatialvid-sample04 frodobots-u04; do
  ( sleep $((g * 20)); CUDA_VISIBLE_DEVICES=$((g % 4)) $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 24 --out $O/g3_gan1x_$c.mp4 \
      --pt $L/roll400_g3/${c}_F_s0_long.pt --labels "G3 - GAN 1x, step 400" 2>&1 \
      | grep --line-buffered -E "^\[vid\]|Error|Traceback" | sed -u "s/^/[g$g $c] /" ) &
  pids+=($!); g=$((g + 1)); [ $g -eq 4 ] && { for p in "${pids[@]}"; do wait $p; done; pids=(); }
done
for p in "${pids[@]}"; do wait $p; done
ls -la $O
say "ALL DONE"
