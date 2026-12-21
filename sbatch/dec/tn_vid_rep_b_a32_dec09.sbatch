#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-vid-rbA
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-09: 60 s eval videos G3 | REP | B | A3.2 (step 400, CARN off) on the 5 usual rides (user: "Can I see REP, B, A3.2 alongside one another?")
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
O=$A/out/vid_rep_b_a32_dec09; mkdir -p $O
cd $A/code; export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json \
  ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM OMP_NUM_THREADS=16 TMPDIR=/tmp
g=0; for c in frodobots-a20 frodobots-m89 spatialvid-sample13 spatialvid-sample04 frodobots-u04; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $E/bin/python3.10 multi_video.py --ffmpeg $E/bin/ffmpeg --crf 28 --out $O/g3_rep_b_a32_$c.mp4 \
      --pt $A/out/long/roll400_g3/${c}_F_s0_long.pt $A/out/long/roll400_rep/${c}_F_s0_long.pt $A/out/long/roll400_cg1b/${c}_F_s0_long.pt $A/out/long/roll400_cg1a32/${c}_F_s0_long.pt \
      --labels 'G3 - GAN 1x (control), step 400' 'REP - no GAN, step 400' 'B - F-inverse correction, step 400' 'A3.2 - aligned CARN, step 400' 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $g -eq 4 ] && wait
done; wait; ls -la $O; echo "[VID-RBA] ALL DONE"
