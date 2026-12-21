#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev800-mean05
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-17 (user: "No do it on the node, the usual 5 or 6 video eval please"). MEAN-only run (j9494749, finished) step 800,
# 8 held-out face-clear rides (user: "Or rather, 8 to make maximum use of the node s four GPUs"; 2 per GPU), TRUE actions, 60 s, default UNPINNED inference --seed-chunks 3 --kv-chunks 7 --sink 0.
# Panels: REAL | MEAN-only s800 | no TN s1000 | run 1d s1000 (existing unpinned eval-64 rollouts on the same windows, reused).
# Windows from eval64_dec15_index.json (the index the references used); script stops if a ride's window differs from abl60.
# Lean checkpoint already built at analysis/ckpt/mean05_s800.pt.lean.pt (md5 69d8b985...), symlink -> training ckpt.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/eval64_dec15_index.json
say() { echo "[TN-EV800 $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
RIDES=(fb-green-20240320214048 fb-residential-20240325030824 fb-street-20240323065916 fb-plaza-20240502103852 fb-campus-20240320064102 fb-street-20240407024024 fb-green-20240320070849 fb-residential-20240328053605)
python3 - "${RIDES[@]}" <<PYEOF || { say "window mismatch"; exit 1; }
import json,sys
a={r["context_id"]:(r["zarr"],r["offset"]) for r in json.load(open("$A/bundles/abl60_dec15_index.json"))["rows"]}
e={r["context_id"]:(r["zarr"],r["offset"]) for r in json.load(open("$A/bundles/eval64_dec15_index.json"))["rows"]}
bad=[c for c in sys.argv[1:] if a.get(c)!=e.get(c) or e.get(c) is None]
print("windows", {c:e.get(c) for c in sys.argv[1:]}); sys.exit(1 if bad else 0)
PYEOF
CK=$A/ckpt/mean05_s800.pt.lean.pt
[ -s $CK ] || { say "missing $CK"; exit 1; }
for c in "${RIDES[@]}"; do for r in e64_notn_s1000 e64_r1d_s1000; do [ -s $A/out/long/$r/${c}_TRUE_s0_long.pt ] || { say "missing ref $r $c"; exit 1; }; done; done
PIN="--seed-chunks 3 --kv-chunks 7 --sink 0"
TAG=tr_mean05_s800_nopin_60s
gen() { local g=$1; shift
  CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $CK --tag $TAG --contexts "$@" \
    --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback" | sed -u "s/^/[gpu$g] /"; }
gen 0 ${RIDES[0]} ${RIDES[4]} & gen 1 ${RIDES[1]} ${RIDES[5]} & gen 2 ${RIDES[2]} ${RIDES[6]} & gen 3 ${RIDES[3]} ${RIDES[7]} & wait
say "rollouts=$(ls $A/out/long/$TAG/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"
V=$A/out/vid_ev800_mean05; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/ev800_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | MEAN-only (TN MEAN 46.84, M1=M2=TV=0) s800 vs no TN s1000, run 1d s1000" \
      --pt $A/out/long/$TAG/${c}_TRUE_s0_long.pt $A/out/long/e64_notn_s1000/${c}_TRUE_s0_long.pt $A/out/long/e64_r1d_s1000/${c}_TRUE_s0_long.pt \
      --labels "MEAN-only s800 (final)" "No TN s1000" "Run 1d s1000 (full recipe)" 2>&1 | grep -E '^\[vid\] done|Error|Traceback' ) &
  g=$(( (g + 1) % 4 )); [ $g -eq 0 ] && wait
done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
