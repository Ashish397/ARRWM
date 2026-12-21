#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev1f
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 run 1f check at step $STEP (sbatch --export=ALL,STEP=400,R1F_CKPT=/path/phase1_step0000400.pt). Pre-registered:
# run 1f (trained pinned; evaluated pinned = as trained) vs run 1d at the SAME step as trained and with inference pinning;
# 8 held-out moving rides, TRUE actions, 30 s; mangle detector scored locally; videos REAL | 1d | 1d+pin | 1f.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TN-EV1F $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
RIDES=(fb-green-20240320214048 fb-green-20240320070849 fb-plaza-20240502103852 fb-plaza-20240315005637 fb-campus-20240320064102 fb-residential-20240328053605 fb-street-20240323065916 fb-street-20240407024024)
mklean() { [ -s "$1.lean.pt" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$1" 2>&1 | tail -1; }
R1D=$(r1d_ckpt $STEP); mklean $R1D; mklean $R1F_CKPT
for c in $R1D.lean.pt $R1F_CKPT.lean.pt; do [ -s $c ] || { say "missing $c"; exit 1; }; done
gen() { local g=$1 tag=$2 ck=$3; shift 3
  CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $ck --tag $tag --contexts "${RIDES[@]}" \
    --action TRUE --gen-chunks 40 --seed 0 --carn-commit off --out $A/out/long "$@" 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback" | sed -u "s/^/[$tag] /"; }
gen 0 tr_r1d_s${STEP}_base $R1D.lean.pt --seed-chunks 3 --kv-chunks 7 &
gen 1 tr_r1d_s${STEP}_s3pin $R1D.lean.pt --seed-chunks 3 --kv-chunks 10 --sink 9 &
gen 2 tr_r1f_s${STEP}_s3pin $R1F_CKPT.lean.pt --seed-chunks 3 --kv-chunks 10 --sink 9 &
wait; say "ROLLOUTS DONE"
V=$A/out/vid_r1f_s$STEP; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/r1f_vs_r1d_s${STEP}_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 40 --carn-commit off | 1d: --kv-chunks 7 | 1d+pin, 1f: --seed-chunks 3 --kv-chunks 10 --sink 9 | step $STEP" \
      --pt $A/out/long/tr_r1d_s${STEP}_base/${c}_TRUE_s0_long.pt $A/out/long/tr_r1d_s${STEP}_s3pin/${c}_TRUE_s0_long.pt $A/out/long/tr_r1f_s${STEP}_s3pin/${c}_TRUE_s0_long.pt \
      --labels "Run 1d s$STEP (as trained, no pin)" "Run 1d s$STEP + pin at inference" "Run 1f s$STEP (trained with pin)" 2>&1 | grep -E '^\[vid\] done|Error|Traceback' ) &
  g=$(( (g + 1) % 4 )); [ $g -eq 0 ] && wait
done; wait
say "ALL DONE $V"
