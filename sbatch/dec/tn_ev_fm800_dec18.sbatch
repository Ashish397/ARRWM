#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev-fm800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 (user: "and queue the 800 eval"; earlier "I want the campus ones with held turns in the eval"). ONE node.
# 60-s eval of the frame-level run j9578458 at its final checkpoint (step 800): TRUE actions, UNPINNED.
# Rides: the 3 standard ones (abl60 windows) + the held-turn campus/plaza windows of the eval64 panel.
# Videos: REAL | frame-level s800 | frame-level s600 | Run 1d s800 | no TN s800 (the last three already exist).
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TN-EV-FM800 $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
STD=(fb-green-20240320070849 fb-residential-20240325030824 fb-street-20240323065916)
E64=(fb-campus-20240323030313 fb-campus-20240323030313-w2 fb-campus-20240320064102 fb-plaza-20240315005637)
P=dmd10k_phase3_pureroll_asdesigned_dec11_2n
SRC=$LG/${P}_R1d_TNFM_b8_dec18/${P}_R1d_TNFM_b8_dec18_j9578458/phase1_step0000800.pt
# the checkpoint may still be being written: wait until its size is stable (max 6 min)
p=-1; for i in $(seq 1 36); do s=$(stat -c %s $SRC 2>/dev/null || echo 0); [ "$s" -gt 46000000000 ] && [ "$s" = "$p" ] && break; p=$s; sleep 10; done
[ "$s" -gt 46000000000 ] && [ "$s" = "$p" ] || { say "checkpoint not complete: $SRC ($s bytes)"; exit 1; }
CK=$A/ckpt/tnfm_b8_s800_dec18.pt; [ -e $CK ] || ln -s $SRC $CK
[ -s $CK.lean.pt ] || $NUMA $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" $CK 2>&1 | tail -1
[ -s $CK.lean.pt ] || { say "lean build failed"; exit 1; }
say "lean checkpoint ready"
for c in "${STD[@]}"; do for d in tr_tnfm_b8_s600_nopin_60s tr_r1d_s800_nopin_60s tr_notn_s800_nopin_60s_at17; do [ -s $A/out/long/$d/${c}_TRUE_s0_long.pt ] || { say "missing $d/$c"; exit 1; }; done; done
for c in "${E64[@]}"; do for d in tr_tnfm_b8_s600_nopin_60s_e64win tr_r1d_s800_nopin_60s_e64win tr_notn_s800_nopin_60s_e64win; do [ -s $A/out/long/$d/${c}_TRUE_s0_long.pt ] || { say "missing $d/$c"; exit 1; }; done; done
PIN="--seed-chunks 3 --kv-chunks 7 --sink 0"
gen() { # $1 = gpu, $2 = bundle index, $3 = tag, $4 = ride
  CUDA_VISIBLE_DEVICES=$1 ARRWM_DEVICE=cuda:0 ARRWM_BUNDLES=$2 $NUMA $PY gen_long_true.py --ckpt $CK.lean.pt --tag $3 --contexts $4 \
    --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback|^  File|assert" | sed -u "s/^/[fm800 $4] /"; }
g=0; for c in "${E64[@]}"; do gen $g $A/bundles/eval64_dec15_index.json tr_tnfm_b8_s800_nopin_60s_e64win $c & g=$((g+1)); done; wait
g=0; for c in "${STD[@]}"; do gen $g $A/bundles/abl60_dec15_index.json tr_tnfm_b8_s800_nopin_60s $c & g=$((g+1)); done; wait
n1=$(ls $A/out/long/tr_tnfm_b8_s800_nopin_60s_e64win/*_TRUE_s0_long.pt 2>/dev/null | wc -l); n2=$(ls $A/out/long/tr_tnfm_b8_s800_nopin_60s/*_TRUE_s0_long.pt 2>/dev/null | wc -l)
say "rollouts e64win=$n1 std=$n2"; [ "$n1" = 4 ] && [ "$n2" = 3 ] || exit 1
V=$A/out/vid_ev_fm_dec18_s800; mkdir -p $V
vid() { # $1 = gpu, $2 = bundle index, $3 = dir suffix for frame/r1d, $4 = no-TN dir, $5 = ride
  CUDA_VISIBLE_DEVICES=$1 ARRWM_BUNDLES=$2 $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 3 --out $V/ev_fm_s800_$5.mp4 \
    --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | Dec-18 frame-level TN s800 vs s600 (batch 8) vs Run 1d s800 vs no TN s800 (batch 16)" \
    --pt $A/out/long/tr_tnfm_b8_s800_nopin_60s$3/$5_TRUE_s0_long.pt $A/out/long/tr_tnfm_b8_s600_nopin_60s$3/$5_TRUE_s0_long.pt $A/out/long/tr_r1d_s800_nopin_60s$3/$5_TRUE_s0_long.pt $A/out/long/$4/$5_TRUE_s0_long.pt \
    --labels "Frame-level TN s800" "Frame-level TN s600" "Run 1d s800" "No TN s800" 2>&1 | grep -E '^\[vid\]|Error|Traceback|^  File|assert' | sed -u "s/^/[$5] /"; }
g=0; for c in "${E64[@]}"; do vid $g $A/bundles/eval64_dec15_index.json _e64win tr_notn_s800_nopin_60s_e64win $c & g=$((g+1)); done; wait
g=0; for c in "${STD[@]}"; do vid $g $A/bundles/abl60_dec15_index.json "" tr_notn_s800_nopin_60s_at17 $c & g=$((g+1)); done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
