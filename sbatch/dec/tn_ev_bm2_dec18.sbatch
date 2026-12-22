#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev-bm2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 (user: "run it to 800 steps but every 200 steps schedule an eval so we can monitor it"): mid-run eval of the
# Dec-18 run j9569525 at checkpoint EV_STEP (200/400/600/800) while it keeps training. Same protocol as j9554816:
# 3 held-out rides, TRUE actions, 60 s, UNPINNED (--seed-chunks 3 --kv-chunks 7 --sink 0). One ride per GPU.
# Videos: REAL | this run s<EV_STEP> | no TN s800 | no TN s1000 (the no-TN rollouts already exist from j9554816).
set -uo pipefail
: "${EV_STEP:?set EV_STEP=200|400|600|800}"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
say() { echo "[TN-EV-BM2 $(date -u +%FT%TZ) j$SLURM_JOB_ID s$EV_STEP] $*"; }
cd $A/code
RIDES=(fb-green-20240320070849 fb-residential-20240325030824 fb-street-20240323065916)
RUN=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_2n_R1d_TNBM2_b8_dec18/dmd10k_phase3_pureroll_asdesigned_dec11_2n_R1d_TNBM2_b8_dec18_j9569525
SRC=$RUN/phase1_step$(printf %07d $EV_STEP).pt
NAME=tnbm2_b8_s$EV_STEP
[ -s $SRC ] || { say "missing $SRC"; exit 1; }
CK=$A/ckpt/${NAME}_dec18.pt; [ -e $CK ] || ln -s $SRC $CK
[ -s $CK.lean.pt ] || $NUMA $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" $CK 2>&1 | tail -1
[ -s $CK.lean.pt ] || { say "lean build failed"; exit 1; }
say "lean checkpoint ready"
PIN="--seed-chunks 3 --kv-chunks 7 --sink 0"
TAG=tr_${NAME}_nopin_60s
g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $CK.lean.pt --tag $TAG --contexts $c \
      --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback|^  File|assert" | sed -u "s/^/[$NAME $c] /" ) &
  g=$((g+1)); done; wait
say "rollouts=$(ls $A/out/long/$TAG/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"
V=$A/out/vid_ev_bm2_dec18_s$EV_STEP; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/ev_bm2_s${EV_STEP}_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | Dec-18 run s$EV_STEP (batch 8) vs no TN s800, s1000 (batch 16)" \
      --pt $A/out/long/$TAG/${c}_TRUE_s0_long.pt $A/out/long/tr_notn_s800_nopin_60s_at17/${c}_TRUE_s0_long.pt $A/out/long/tr_notn_s1000_nopin_60s_at17/${c}_TRUE_s0_long.pt \
      --labels "Dec-18 run s$EV_STEP (TN final pass + online critic)" "No TN s800" "No TN s1000" 2>&1 | grep -E '^\[vid\]|Error|Traceback|^  File|assert' | sed -u "s/^/[$c] /" ) &
  g=$((g+1)); done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
