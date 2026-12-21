#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev500tw-mean05
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:15:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-16 (user: training videos of no TN and 1d around the checkpoint step -> their seeds -> roll out eval-style from the
# MEAN-only checkpoint; the training clips are the references; "DONT DO THIS NOW ON STEP 200, FIND STEP 400" + "can you queue one for the step 500 checkpoint as well").
# MEAN-only (j9494749) step 500, normal eval (no pinning: --seed-chunks 3 --kv-chunks 7 --sink 0, TRUE actions) seeded from the
# training windows of the step-481/496/511 clips (no clip at 501: samples every 15 steps) (identical windows in 1d, no TN, MEAN-only; seed = zarr [w0, w0+9)):
#   s481: 20240411174040 w0=570 (78 ch: ride ends at 813) | s496: 20240322142236 w0=240 (80 ch) | s511: 20240319011441 w0=390 (80 ch)
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TN-EV500TW $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
B=$A/out/trainwin_s500_dec16; mkdir -p $B
python3 - $B/cand.json <<'PY'
import json, sys
rows = [dict(context_id=f"fb-trainwin-{z}-w{o}", zarr=f"{z}.zarr", offset=o, end=o + 9 + 3 * g + 0, scene="train", stationary=False,
             moving_frac=1.0, source=f"train clip step {s}") for s, z, o, g in
        [(481, "20240411174040", 570, 78), (496, "20240322142236", 240, 80), (511, "20240319011441", 390, 80)]]
json.dump({"rows": rows}, open(sys.argv[1], "w"), indent=1)
PY
[ -s $B/candidates_index.json ] || { CUDA_VISIBLE_DEVICES=0 $PY build_trainwin.py $B/cand.json $B 2>&1 | grep -v -i warn; }
python3 -c "import json,sys; h=json.load(open(sys.argv[1])); r=json.load(open(sys.argv[2]))['rows']; h['rows']=r; h['panel_id']='trainwin-s500-dec16'; json.dump(h,open(sys.argv[3],'w'),indent=1)" \
  $A/bundles/abl60_dec15_index.json $B/candidates_index.json $B/index.json
export ARRWM_BUNDLES=$B/index.json
SRC=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_MEAN05_dec16/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_MEAN05_dec16_j9494749/phase1_step0000500.pt
# Submitted before step 500 was saved (user: "submit it now"): wait for the trainer's single-write completion line (max 40 min).
TL=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/logs/ADP_R1d_MEAN05_dec16_j9494749.log
for i in $(seq 1 80); do grep -q 'written inline (single write) to .*phase1_step0000500.pt' $TL && break; sleep 30; done
grep -q 'written inline (single write) to .*phase1_step0000500.pt' $TL || { say "step 500 never saved"; exit 1; }
say "step 500 saved"
[ -s $SRC ] || { say "missing $SRC"; exit 1; }
CK=$A/ckpt/mean05_s500.pt; [ -e $CK ] || ln -s $SRC $CK
[ -s $CK.lean.pt ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" $CK 2>&1 | tail -1
[ -s $CK.lean.pt ] || { say "lean build failed"; exit 1; }
TAG=tr_mean05_s500_trainwin_nopin
RIDES=(fb-trainwin-20240411174040-w570 fb-trainwin-20240322142236-w240 fb-trainwin-20240319011441-w390); GC=(78 80 80)
for k in 0 1 2; do c=${RIDES[$k]}
  ( CUDA_VISIBLE_DEVICES=$k ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $CK.lean.pt --tag $TAG --contexts $c \
      --action TRUE --gen-chunks ${GC[$k]} --seed 0 --carn-commit off --out $A/out/long --seed-chunks 3 --kv-chunks 7 --sink 0 2>&1 \
      | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback" | sed -u "s/^/[$c] /" ) &
done; wait
say "rollouts=$(ls $A/out/long/$TAG/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"
V=$A/out/vid_ev500tw_mean05; mkdir -p $V
for k in 0 1 2; do c=${RIDES[$k]}
  ( CUDA_VISIBLE_DEVICES=$k $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 28 --cols 2 --out $V/ev500tw_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks ${GC[$k]} --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | MEAN-only s500, seeded from the training window" \
      --pt $A/out/long/$TAG/${c}_TRUE_s0_long.pt --labels "MEAN-only s500 eval (IN TRAINING DATA)" 2>&1 | grep -E '^\[vid\] done|Error|Traceback' ) &
done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
