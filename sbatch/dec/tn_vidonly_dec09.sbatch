#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-vidonly
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue
# Dec-09 render-only: 60 s videos of existing eval rollouts. Env: VID_TAGS (space-separated tags under out/long),
# VID_LABELS (pipe-separated, NO commas), VID_NAME (output folder suffix).
set -u
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
O=$A/out/vid_$VID_NAME; mkdir -p $O
cd $A/code; export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json \
  ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM OMP_NUM_THREADS=16 TMPDIR=/tmp
IFS='|' read -r -a LABS <<< "$VID_LABELS"
g=0; for c in frodobots-a20 frodobots-m89 spatialvid-sample13 spatialvid-sample04 frodobots-u04; do
  PTS=(); for t in $VID_TAGS; do PTS+=($A/out/long/$t/${c}_F_s0_long.pt); done
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $E/bin/python3.10 multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --out $O/${VID_NAME}_$c.mp4 \
      --pt "${PTS[@]}" --labels "${LABS[@]}" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait; ls -la $O; echo "[VIDONLY] ALL DONE"
