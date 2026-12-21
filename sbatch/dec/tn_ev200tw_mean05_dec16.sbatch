#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev200tw-mean05
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-16 (user: "get those seeds and put those in for step 200 eval on mean only" / "just run normal eval on those clips on
# mean only. and for reference put the training versions in for the other two"). MEAN-only (j9494749) step 200, normal eval
# (no pinning: --seed-chunks 3 --kv-chunks 7 --sink 0, TRUE actions, 60 s) seeded from the 3 TRAINING windows of the
# step-196/201/211 training clips (same windows in run 1d, no TN and MEAN-only; seed = zarr [w0, w0+9)):
#   s196: 20240322233716 w0=66 | s201: 20240321070116 w0=1038 | s211: 20240408144638 w0=84   (all IN TRAINING DATA)
# Videos here are REAL | MEAN-only s200; the 1d/no-TN training clips are stacked on locally.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TN-EV200TW $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
B=$A/out/trainwin_s200_dec16; mkdir -p $B
python3 - $B/cand.json <<'PY'
import json, sys
rows = [dict(context_id=f"fb-trainwin-{z}-w{o}", zarr=f"{z}.zarr", offset=o, scene="train", stationary=False, moving_frac=1.0, source=f"train clip step {s}")
        for s, z, o in [(196, "20240322233716", 66), (201, "20240321070116", 1038), (211, "20240408144638", 84)]]
json.dump({"rows": rows}, open(sys.argv[1], "w"), indent=1)
PY
[ -s $B/candidates_index.json ] || { CUDA_VISIBLE_DEVICES=0 $PY build_eval64.py $B/cand.json $B 2>&1 | grep -v -i warn; }
# FIX (1st try j9498759 failed: KeyError neutral_prompt_embedding): index header (neutral prompt etc.) copied from the
# held-out eval index, rows from the training-window bundles.
python3 -c "import json,sys; h=json.load(open(sys.argv[1])); r=json.load(open(sys.argv[2]))['rows']; h['rows']=r; h['panel_id']='trainwin-s200-dec16'; json.dump(h,open(sys.argv[3],'w'),indent=1)" \
  $A/bundles/abl60_dec15_index.json $B/candidates_index.json $B/index.json
export ARRWM_BUNDLES=$B/index.json
[ -s $ARRWM_BUNDLES ] || { say "bundle build failed"; exit 1; }
CK=$A/ckpt/mean05_s200.pt.lean.pt; [ -s $CK ] || { say "missing $CK"; exit 1; }
RIDES=(fb-trainwin-20240322233716-w66 fb-trainwin-20240321070116-w1038 fb-trainwin-20240408144638-w84)
TAG=tr_mean05_s200_trainwin_nopin_60s
g=0; for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $CK --tag $TAG --contexts $c \
      --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long --seed-chunks 3 --kv-chunks 7 --sink 0 2>&1 \
      | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback" | sed -u "s/^/[$c] /" ) &
  g=$((g+1)); done; wait
say "rollouts=$(ls $A/out/long/$TAG/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"
V=$A/out/vid_ev200tw_mean05; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 28 --cols 2 --out $V/ev200tw_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | MEAN-only s200, seeded from training window" \
      --pt $A/out/long/$TAG/${c}_TRUE_s0_long.pt --labels "MEAN-only s200 eval (IN TRAINING DATA)" 2>&1 | grep -E '^\[vid\] done|Error|Traceback' ) &
  g=$((g+1)); done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
