#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev600-tnbm-vid
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18: video step only for the step-600 eval of R1d_TNBM_b8_dec17 (rollouts already made by j9553787 in
# out/long/tr_tnbm_b8_s600_nopin_60s). j9553787's videos failed truth_video.py's "same true actions in every panel" check:
# the Dec-15 eval-64 reference rollouts (no TN s1000, 1d s1000) used the old drifting action timing. So the panels here are
# REAL | block-match TN s600 only; no reference panels. No rollouts are run in this job.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
say() { echo "[TN-EV600-TNBM-VID $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
RIDES=(fb-green-20240320070849 fb-residential-20240325030824 fb-street-20240323065916)
TAG=tr_tnbm_b8_s600_nopin_60s
V=$A/out/vid_ev600_tnbm; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  [ -s $A/out/long/$TAG/${c}_TRUE_s0_long.pt ] || { say "missing rollout $c"; exit 1; }
done
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/ev600_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | block-match TN (W=5, batch 8) step 600" \
      --pt $A/out/long/$TAG/${c}_TRUE_s0_long.pt \
      --labels "Block-match TN s600 (new run)" 2>&1 | grep -E '^\[vid\]|Error|Traceback|^  File|assert' | sed -u "s/^/[$c] /" ) &
  g=$((g+1)); done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
