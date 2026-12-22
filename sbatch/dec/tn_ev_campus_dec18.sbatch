#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev-campus
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 (user: "There were some other campus videos, can you pull them up and make rollouts of them please, one of
# them had a large turn - I want the campus ones with held turns in the eval"). ONE node. Campus windows of the 64-ride
# eval panel that contain held turns (all on the held-out list): 20240323030313 (12-s hard left, steer to -0.99),
# 20240323030313-w2 (4.5-s left then long right), 20240320064102 (long gentle left). Same protocol as the frame-level
# eval: TRUE actions, 60 s, UNPINNED. Rollouts for frame-level s<EV_STEP>, Run 1d s<R1D_STEP>, no TN s<EV_NOTN>;
# videos REAL | frame-level | Run 1d | no TN. Rollouts that already exist are not regenerated.
set -uo pipefail
: "${EV_STEP:?set EV_STEP}"; : "${R1D_STEP:?set R1D_STEP}"; : "${EV_NOTN:?set EV_NOTN}"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/eval64_dec15_index.json
say() { echo "[TN-EV-CAMPUS $(date -u +%FT%TZ) j$SLURM_JOB_ID s$EV_STEP r1d$R1D_STEP notn$EV_NOTN] $*"; }
cd $A/code
RIDES=(fb-campus-20240323030313 fb-campus-20240323030313-w2 fb-campus-20240320064102)
[ -n "${EV_RIDES:-}" ] && RIDES=($EV_RIDES)      # optional override, space-separated context ids of the eval64 panel
declare -A CK TAG
CK[fm]=$A/ckpt/tnfm_b8_s${EV_STEP}_dec18.pt.lean.pt;  TAG[fm]=tr_tnfm_b8_s${EV_STEP}_nopin_60s_e64win
CK[r1d]=$(r1d_ckpt $R1D_STEP).lean.pt;                 TAG[r1d]=tr_r1d_s${R1D_STEP}_nopin_60s_e64win
CK[notn]=$A/ckpt/notn_s${EV_NOTN}_dec18.pt.lean.pt;    TAG[notn]=tr_notn_s${EV_NOTN}_nopin_60s_e64win
for k in fm r1d notn; do [ -s ${CK[$k]} ] || { say "missing ${CK[$k]}"; exit 1; }; done
PIN="--seed-chunks 3 --kv-chunks 7 --sink 0"
for k in fm r1d notn; do g=0
  for c in "${RIDES[@]}"; do
    [ -s $A/out/long/${TAG[$k]}/${c}_TRUE_s0_long.pt ] && { g=$((g+1)); continue; }
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt ${CK[$k]} --tag ${TAG[$k]} --contexts $c \
        --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback|^  File|assert" | sed -u "s/^/[$k $c] /" ) &
    g=$((g+1)); done; wait
  n=$(ls $A/out/long/${TAG[$k]}/*_TRUE_s0_long.pt 2>/dev/null | wc -l); say "rollouts $k=$n"; [ "$n" -ge 3 ] || exit 1
done
V=$A/out/vid_ev_campus_dec18_s${EV_STEP}_r1d${R1D_STEP}_notn${EV_NOTN}; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/ev_campus_s${EV_STEP}_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | Dec-18 campus held turns: frame-level TN s$EV_STEP (batch 8) vs Run 1d s$R1D_STEP (batch 16) vs no TN s$EV_NOTN (batch 16)" \
      --pt $A/out/long/${TAG[fm]}/${c}_TRUE_s0_long.pt $A/out/long/${TAG[r1d]}/${c}_TRUE_s0_long.pt $A/out/long/${TAG[notn]}/${c}_TRUE_s0_long.pt \
      --labels "Frame-level TN s$EV_STEP" "Run 1d s$R1D_STEP" "No TN s$EV_NOTN" 2>&1 | grep -E '^\[vid\]|Error|Traceback|^  File|assert' | sed -u "s/^/[$c] /" ) &
  g=$((g+1)); done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
