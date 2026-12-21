#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev-fm-rd
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 (user: "can you remake these three with step 800 instead of step 1000 for no tn please"): RENDER ONLY, no
# generation. Re-renders the frame-level eval videos from rollouts that already exist, with the no-TN panel taken from
# step EV_NOTN. Panels: REAL | frame-level s<EV_STEP> | frame-level s<EV_PREV> | no TN s<EV_NOTN>.
set -uo pipefail
: "${EV_STEP:?set EV_STEP}"; : "${EV_PREV:?set EV_PREV}"; : "${EV_NOTN:?set EV_NOTN=800|1000}"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
say() { echo "[TN-EV-FM-RD $(date -u +%FT%TZ) j$SLURM_JOB_ID s$EV_STEP notn$EV_NOTN] $*"; }
cd $A/code
RIDES=(fb-green-20240320070849 fb-residential-20240325030824 fb-street-20240323065916)
for c in "${RIDES[@]}"; do for d in tr_tnfm_b8_s${EV_STEP}_nopin_60s tr_tnfm_b8_s${EV_PREV}_nopin_60s tr_notn_s${EV_NOTN}_nopin_60s_at17; do
  [ -s $A/out/long/$d/${c}_TRUE_s0_long.pt ] || { say "missing rollout $d/$c"; exit 1; }; done; done
V=$A/out/vid_ev_fm_dec18_s${EV_STEP}_notn${EV_NOTN}; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/ev_fm_s${EV_STEP}_notn${EV_NOTN}_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | Dec-18 frame-level TN s$EV_STEP vs s$EV_PREV (batch 8) vs no TN s$EV_NOTN (batch 16)" \
      --pt $A/out/long/tr_tnfm_b8_s${EV_STEP}_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_tnfm_b8_s${EV_PREV}_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_notn_s${EV_NOTN}_nopin_60s_at17/${c}_TRUE_s0_long.pt \
      --labels "Frame-level TN s$EV_STEP" "Frame-level TN s$EV_PREV" "No TN s$EV_NOTN" 2>&1 | grep -E '^\[vid\]|Error|Traceback|^  File|assert' | sed -u "s/^/[$c] /" ) &
  g=$((g+1)); done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
