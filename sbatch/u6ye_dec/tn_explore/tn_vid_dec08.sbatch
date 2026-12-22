#!/bin/bash
# Dec-08 side-by-side 60 s videos for the user to view (analysis only, 1 node, decode + encode of existing rollouts):
# G3W (GAN 4x, no CARN) | G3W + CS4's trained CARN G at commit (graft, j9160343) | CS4 retrained (internalisation on).
# Face-free contexts only (FrodoBots overpass frodobots-a20, meadow spatialvid-sample13), command F, seed 0, same noise.
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-vid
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
cd $A/code; J=$SLURM_JOB_ID; L=$A/out/long; O=$A/out/vid_dec08_j$J; mkdir -p $O
say() { echo "[TN-VID $(date -u +%FT%TZ) j$J] $*"; }
say "start node=${SLURM_JOB_NODELIST:-?}"
pids=(); g=0
for c in frodobots-a20 spatialvid-sample13; do
  ( sleep $((g * 20)); CUDA_VISIBLE_DEVICES=$g $PY multi_video.py --ffmpeg $E/bin/ffmpeg --out $O/g3w_graft_cs4_$c.mp4 \
      --pt $L/roll400_g3w/${c}_F_s0_long.pt $L/roll400_g3w_cs4G/${c}_F_s0_long.pt $L/roll400_cs4/${c}_F_s0_long.pt \
      --labels "GAN 4x (G3W), no CARN" "G3W + CARN G at commit" "CS4 retrain (internalised)" 2>&1 \
      | grep --line-buffered -E "^\[vid\]|Error|Traceback" | sed -u "s/^/[g$g $c] /" ) &
  pids+=($!); g=$((g + 1))
done
for p in "${pids[@]}"; do wait $p; done
ls -la $O
say "ALL DONE"
