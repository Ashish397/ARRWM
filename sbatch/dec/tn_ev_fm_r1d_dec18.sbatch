#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev-fm-1d
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 (user: "can you replace the step 400 frame level with run 1d at step 800 or 600 please ... if you have 600 put
# it on if not put on 800"; Run 1d's step-600 checkpoint no longer exists, step 800 does). ONE node:
#  1) 3 rollouts of Run 1d at step R1D_STEP, same protocol as the frame-level eval (TRUE actions, 60 s, UNPINNED);
#  2) videos REAL | frame-level s<EV_STEP> (existing) | Run 1d s<R1D_STEP> | no TN s<EV_NOTN> (existing).
set -uo pipefail
: "${EV_STEP:?set EV_STEP}"; : "${R1D_STEP:?set R1D_STEP}"; : "${EV_NOTN:?set EV_NOTN}"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
say() { echo "[TN-EV-FM-1D $(date -u +%FT%TZ) j$SLURM_JOB_ID s$EV_STEP r1d$R1D_STEP notn$EV_NOTN] $*"; }
cd $A/code
RIDES=(fb-green-20240320070849 fb-residential-20240325030824 fb-street-20240323065916)
CK=$(r1d_ckpt $R1D_STEP).lean.pt; [ -s $CK ] || { say "missing $CK"; exit 1; }
for c in "${RIDES[@]}"; do for d in tr_tnfm_b8_s${EV_STEP}_nopin_60s tr_notn_s${EV_NOTN}_nopin_60s_at17; do
  [ -s $A/out/long/$d/${c}_TRUE_s0_long.pt ] || { say "missing rollout $d/$c"; exit 1; }; done; done
PIN="--seed-chunks 3 --kv-chunks 7 --sink 0"; TAG=tr_r1d_s${R1D_STEP}_nopin_60s
g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $CK --tag $TAG --contexts $c \
      --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback|^  File|assert" | sed -u "s/^/[r1d $c] /" ) &
  g=$((g+1)); done; wait
n=$(ls $A/out/long/$TAG/*_TRUE_s0_long.pt 2>/dev/null | wc -l); say "rollouts r1d_s$R1D_STEP=$n"; [ "$n" = 3 ] || exit 1
V=$A/out/vid_ev_fm_dec18_s${EV_STEP}_r1d${R1D_STEP}_notn${EV_NOTN}; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/ev_fm_s${EV_STEP}_r1d${R1D_STEP}_notn${EV_NOTN}_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | Dec-18 frame-level TN s$EV_STEP (batch 8) vs Run 1d s$R1D_STEP (batch 16) vs no TN s$EV_NOTN (batch 16)" \
      --pt $A/out/long/tr_tnfm_b8_s${EV_STEP}_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/$TAG/${c}_TRUE_s0_long.pt $A/out/long/tr_notn_s${EV_NOTN}_nopin_60s_at17/${c}_TRUE_s0_long.pt \
      --labels "Frame-level TN s$EV_STEP" "Run 1d s$R1D_STEP" "No TN s$EV_NOTN" 2>&1 | grep -E '^\[vid\]|Error|Traceback|^  File|assert' | sed -u "s/^/[$c] /" ) &
  g=$((g+1)); done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
