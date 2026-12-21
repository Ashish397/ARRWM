#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev600-tnbm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 (user: "You have any eval videos? Of the 600s?" -> "Yes"). Block-match TN run R1d_TNBM_b8_dec17 step 600
# (j9550381), mid-run eval: 3 held-out face-clear rides, TRUE actions, 60 s, default UNPINNED inference
# --seed-chunks 3 --kv-chunks 7 --sink 0. Copy of tn_ev200np_mean05_dec16.sbatch with the checkpoint, tag, rides and labels changed.
# Rides: fb-green-20240320214048 dropped (its seed latents 453-455 are encoder-seam latents); fb-green-20240320070849 used instead.
# Panels: REAL | block-match TN s600 | no TN s1000 | run 1d s1000 (existing unpinned eval-64 rollouts, same windows, reused;
# no unpinned s600 references exist; the references were made before the Dec-17 action-timing fix).
# Lean checkpoint is built from a symlink in analysis/ckpt, so nothing is written into the training run's folder.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
say() { echo "[TN-EV600-TNBM $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
RIDES=(fb-green-20240320070849 fb-residential-20240325030824 fb-street-20240323065916)
SRC=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_2n_R1d_TNBM_b8_dec17/dmd10k_phase3_pureroll_asdesigned_dec11_2n_R1d_TNBM_b8_dec17_j9550381/phase1_step0000600.pt
[ -s $SRC ] || { say "missing $SRC"; exit 1; }
CK=$A/ckpt/tnbm_b8_s600.pt; [ -e $CK ] || ln -s $SRC $CK
[ -s $CK.lean.pt ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" $CK 2>&1 | tail -1
[ -s $CK.lean.pt ] || { say "lean build failed"; exit 1; }
PIN="--seed-chunks 3 --kv-chunks 7 --sink 0"
TAG=tr_tnbm_b8_s600_nopin_60s
g=0; for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $CK.lean.pt --tag $TAG --contexts $c \
      --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback" | sed -u "s/^/[$c] /" ) &
  g=$((g+1)); done; wait
say "rollouts=$(ls $A/out/long/$TAG/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"
V=$A/out/vid_ev600_tnbm; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/ev600_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | block-match TN (W=5, batch 8) s600 vs no TN s1000, run 1d s1000" \
      --pt $A/out/long/$TAG/${c}_TRUE_s0_long.pt $A/out/long/e64_notn_s1000/${c}_TRUE_s0_long.pt $A/out/long/e64_r1d_s1000/${c}_TRUE_s0_long.pt \
      --labels "Block-match TN s600 (new run)" "No TN s1000" "Run 1d s1000 (full recipe)" 2>&1 | grep -E '^\[vid\] done|Error|Traceback' ) &
  g=$((g+1)); done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
