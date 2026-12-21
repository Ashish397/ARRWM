#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-evcmp-tnbm-notn
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 (user: "Investigate, find the cause of failure, get the eval vids for no TN"). Same 3 held-out rides, TRUE actions
# (corrected Dec-17 timing), 60 s, UNPINNED (--seed-chunks 3 --kv-chunks 7 --sink 0), as the step-600 eval j9553787.
# Rollouts (one checkpoint per GPU, its 3 rides in sequence): no TN s800, no TN s1000 (run j9436237),
# block-match TN run s200 and s400 (step trend of the new run; numbers only). Existing: block-match TN s600 (j9553787).
# Videos: REAL | block-match TN s600 | no TN s800 | no TN s1000.  Lean checkpoints are built from symlinks in analysis/ckpt.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
say() { echo "[TN-EVCMP $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
RIDES=(fb-green-20240320070849 fb-residential-20240325030824 fb-street-20240323065916)
NB=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_2n_R1d_TNBM_b8_dec17/dmd10k_phase3_pureroll_asdesigned_dec11_2n_R1d_TNBM_b8_dec17
NT=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOTN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOTN_dec15_j9436237
NAMES=(notn_s800 notn_s1000 tnbm_b8_s200 tnbm_b8_s400)
SRCS=($NT/phase1_step0000800.pt $NT/phase1_step0001000.pt ${NB}_j9545942/phase1_step0000200.pt ${NB}_j9548000/phase1_step0000400.pt)
for i in 0 1 2 3; do [ -s ${SRCS[$i]} ] || { say "missing ${SRCS[$i]}"; exit 1; }; done
for i in 0 1 2 3; do
  ( CK=$A/ckpt/${NAMES[$i]}_dec18.pt; [ -e $CK ] || ln -s ${SRCS[$i]} $CK
    [ -s $CK.lean.pt ] || $NUMA $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" $CK 2>&1 | tail -1 ) &
done; wait
for i in 0 1 2 3; do [ -s $A/ckpt/${NAMES[$i]}_dec18.pt.lean.pt ] || { say "lean build failed ${NAMES[$i]}"; exit 1; }; done
say "lean checkpoints ready"
PIN="--seed-chunks 3 --kv-chunks 7 --sink 0"
for i in 0 1 2 3; do
  ( for c in "${RIDES[@]}"; do
      CUDA_VISIBLE_DEVICES=$i ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $A/ckpt/${NAMES[$i]}_dec18.pt.lean.pt --tag tr_${NAMES[$i]}_nopin_60s_at17 --contexts $c \
        --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback|^  File|assert" | sed -u "s/^/[${NAMES[$i]} $c] /"
    done ) &
done; wait
for i in 0 1 2 3; do say "rollouts ${NAMES[$i]}=$(ls $A/out/long/tr_${NAMES[$i]}_nopin_60s_at17/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"; done
V=$A/out/vid_evcmp_tnbm_notn; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/evcmp_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | block-match TN s600 (batch 8) vs no TN s800, s1000 (batch 16)" \
      --pt $A/out/long/tr_tnbm_b8_s600_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_notn_s800_nopin_60s_at17/${c}_TRUE_s0_long.pt $A/out/long/tr_notn_s1000_nopin_60s_at17/${c}_TRUE_s0_long.pt \
      --labels "Block-match TN s600 (new run)" "No TN s800" "No TN s1000" 2>&1 | grep -E '^\[vid\]|Error|Traceback|^  File|assert' | sed -u "s/^/[$c] /" ) &
  g=$((g+1)); done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
