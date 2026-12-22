#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev-fm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 (user: "Ok can you queue a step 400 eval please"): 60-s eval of the frame-level run j9578458 ONLY at checkpoint
# EV_STEP on ONE node (the block-level control ended at step 200). Same protocol as tn_ev_fmctl_dec18.sbatch: 3 held-out
# rides, TRUE actions, 60 s, UNPINNED (--seed-chunks 3 --kv-chunks 7 --sink 0). 3 rollouts on 3 GPUs.
# Videos: REAL | frame-level s<EV_STEP> | frame-level s200 (existing rollout, j9583776) | no TN s1000 (existing, j9554816).
set -uo pipefail
: "${EV_STEP:?set EV_STEP=400|600|800}"
EV_PREV=${EV_PREV:-200}          # earlier checkpoint shown beside it (its rollouts must already exist)
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
say() { echo "[TN-EV-FM $(date -u +%FT%TZ) j$SLURM_JOB_ID s$EV_STEP] $*"; }
cd $A/code
RIDES=(fb-green-20240320070849 fb-residential-20240325030824 fb-street-20240323065916)
P=dmd10k_phase3_pureroll_asdesigned_dec11_2n
declare -A RUN NAME
RUN[fm]=$LG/${P}_R1d_TNFM_b8_dec18/${P}_R1d_TNFM_b8_dec18_j9578458
NAME[fm]=tnfm_b8_s$EV_STEP
for k in fm; do
  SRC=${RUN[$k]}/phase1_step$(printf %07d $EV_STEP).pt
  [ -s $SRC ] || { say "missing $SRC"; exit 1; }
  CK=$A/ckpt/${NAME[$k]}_dec18.pt; [ -e $CK ] || ln -s $SRC $CK
  ( [ -s $CK.lean.pt ] || $NUMA $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" $CK 2>&1 | tail -1 ) &
done; wait
for k in fm; do [ -s $A/ckpt/${NAME[$k]}_dec18.pt.lean.pt ] || { say "lean build failed for $k"; exit 1; }; done
say "lean checkpoints ready"
PIN="--seed-chunks 3 --kv-chunks 7 --sink 0"
g=0
for k in fm; do
  CK=$A/ckpt/${NAME[$k]}_dec18.pt; TAG=tr_${NAME[$k]}_nopin_60s
  for c in "${RIDES[@]}"; do
    ( CUDA_VISIBLE_DEVICES=$((g % 4)) ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $CK.lean.pt --tag $TAG --contexts $c \
        --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback|^  File|assert" | sed -u "s/^/[${NAME[$k]} $c] /" ) &
    g=$((g+1)); done
done; wait
for k in fm; do say "rollouts ${NAME[$k]}=$(ls $A/out/long/tr_${NAME[$k]}_nopin_60s/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"; done
V=$A/out/vid_ev_fm_dec18_s$EV_STEP; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/ev_fm_s${EV_STEP}_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | Dec-18 frame-level TN s$EV_STEP vs s$EV_PREV (batch 8) vs no TN s1000 (batch 16)" \
      --pt $A/out/long/tr_${NAME[fm]}_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_tnfm_b8_s${EV_PREV}_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_notn_s1000_nopin_60s_at17/${c}_TRUE_s0_long.pt \
      --labels "Frame-level TN s$EV_STEP" "Frame-level TN s$EV_PREV" "No TN s1000" 2>&1 | grep -E '^\[vid\]|Error|Traceback|^  File|assert' | sed -u "s/^/[$c] /" ) &
  g=$((g+1)); done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
