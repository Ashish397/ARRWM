#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-evalvid
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:15:00
#SBATCH --no-requeue
# Dec-09 (user: "always make videos"): 32-ride eval (CARN off) of one checkpoint, then 60 s videos for 5 rides:
#   panels = $VID_REFS (tags under out/long, e.g. "roll600_g3c4 roll600_cg1a41c4") + this run. Env: ARM_TAG ARM_DARM ARM_JOB
#   ARM_STEP, VID_REFS, VID_LABELS (pipe-separated labels for the refs), RUN_LABEL. NO COMMAS in labels: sbatch --export splits on them.
set -u
cd /scratch/u6ye/as1748.u6ye/ARRWM
ARM_REF=none ARM_CARN=off bash sbatch/dec/tn_eval_arm_dec07.sbatch
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
O=$A/out/vid_${ARM_TAG}; mkdir -p $O
cd $A/code; export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json \
  ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM OMP_NUM_THREADS=16 TMPDIR=/tmp
IFS='|' read -r -a LABS <<< "$VID_LABELS"
g=0; for c in frodobots-a20 frodobots-m89 spatialvid-sample13 spatialvid-sample04 frodobots-u04; do
  PTS=(); for t in $VID_REFS; do PTS+=($A/out/long/$t/${c}_F_s0_long.pt); done; PTS+=($A/out/long/$ARM_TAG/${c}_F_s0_long.pt)
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $E/bin/python3.10 multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --out $O/${ARM_TAG}_$c.mp4 \
      --pt "${PTS[@]}" --labels "${LABS[@]}" "$RUN_LABEL" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait; ls -la $O
echo "[EVALVID] ALL DONE"
