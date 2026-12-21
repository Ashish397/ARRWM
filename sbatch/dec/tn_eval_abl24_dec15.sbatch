#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-evabl24
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-15 ablation check at step $STEP on 24 held-out rides (user: triple the contexts): 19 moving + 5 stationary
# (bundles/abl24_dec15_index.json). Run 1d vs no-CARN vs no-G, default pinned inference (--seed-chunks 3 --kv-chunks 10
# --sink 9), TRUE actions, 30 s. Videos REAL | 1d | no CARN | no G; mangle detector scored locally.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl24_dec15_index.json
say() { echo "[TN-EVABL24 $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
RIDES=($(python3 -c "import json; print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "${#RIDES[@]} rides"
SP=$(printf %07d $STEP)
CK_NOCARN=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOCARN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOCARN_dec15_j9424212/phase1_step$SP.pt
CK_NOG=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOG_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOG_dec15_j9423735/phase1_step$SP.pt
R1D=$(r1d_ckpt $STEP)
mklean() { [ -s "$1.lean.pt" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$1" 2>&1 | tail -1; }
PIN="--seed-chunks 3 --kv-chunks 10 --sink 9"
gen() { local g=$1 tag=$2 ck=$3; shift 3
  CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $ck --tag $tag --contexts "$@" \
    --action TRUE --gen-chunks 40 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback" | sed -u "s/^/[$tag] /"; }
( mklean $CK_NOCARN; [ -s $CK_NOCARN.lean.pt ] && gen 0 tr_nocarn_s${STEP}_s3pin $CK_NOCARN.lean.pt "${RIDES[@]}" || say "missing $CK_NOCARN.lean.pt" ) &
( mklean $CK_NOG; [ -s $CK_NOG.lean.pt ] && gen 1 tr_nog_s${STEP}_s3pin $CK_NOG.lean.pt "${RIDES[@]}" || say "missing $CK_NOG.lean.pt" ) &
mklean $R1D
gen 2 tr_r1d_s${STEP}_s3pin $R1D.lean.pt "${RIDES[@]:0:12}" &
gen 3 tr_r1d_s${STEP}_s3pin $R1D.lean.pt "${RIDES[@]:12}" &
wait
for t in r1d nocarn nog; do say "$t files=$(ls $A/out/long/tr_${t}_s${STEP}_s3pin/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"; done
say "ROLLOUTS DONE"
V=$A/out/vid_abl24_s$STEP; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/abl_s${STEP}_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 40 --carn-commit off --seed-chunks 3 --kv-chunks 10 --sink 9 | step $STEP" \
      --pt $A/out/long/tr_r1d_s${STEP}_s3pin/${c}_TRUE_s0_long.pt $A/out/long/tr_nocarn_s${STEP}_s3pin/${c}_TRUE_s0_long.pt $A/out/long/tr_nog_s${STEP}_s3pin/${c}_TRUE_s0_long.pt \
      --labels "Run 1d s$STEP (full recipe)" "No CARN s$STEP" "No G (F only) s$STEP" 2>&1 | grep -E '^\[vid\] done|Error|Traceback' ) &
  g=$(( (g + 1) % 4 )); [ $g -eq 0 ] && wait
done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
