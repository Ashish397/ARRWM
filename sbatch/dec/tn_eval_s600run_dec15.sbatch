#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ev600
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-15 (user: "do a step 600 eval run for those that have the step 600 checkpoint among what is running now"):
# no TN s600 (j9436237) and MSE ODE s600 (j9437822); Gaussian only has s400. Same protocol as the 60-s ablation eval:
# 22 held-out rides (bundles/abl60_dec15_index.json), TRUE actions, 60 s, default pinned inference. References: run 1d,
# no CARN, no G at s800 (their s600 checkpoints were deleted under the keep-800/1000 rule; their 60-s s800 rollouts exist).
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
say() { echo "[TN-EV600 $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
RIDES=($(python3 -c "import json; print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "${#RIDES[@]} rides"
L=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n
CK_NOTN=${L}_R1d_NOTN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOTN_dec15_j9436237/phase1_step0000600.pt
CK_MSE=${L}_R1d_MSEODE_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_MSEODE_dec15_j9437822/phase1_step0000600.pt
mklean() { [ -s "$1.lean.pt" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$1" 2>&1 | tail -1; }
PIN="--seed-chunks 3 --kv-chunks 10 --sink 9"
gen() { local g=$1 tag=$2 ck=$3; shift 3
  CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $ck --tag $tag --contexts "$@" \
    --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback" | sed -u "s/^/[$tag] /"; }
mklean $CK_NOTN & mklean $CK_MSE & wait
for c in $CK_NOTN.lean.pt $CK_MSE.lean.pt; do [ -s $c ] || { say "missing $c"; exit 1; }; done
gen 0 tr_notn_s600_s3pin_60s $CK_NOTN.lean.pt "${RIDES[@]:0:11}" &
gen 1 tr_notn_s600_s3pin_60s $CK_NOTN.lean.pt "${RIDES[@]:11}" &
gen 2 tr_mse_s600_s3pin_60s $CK_MSE.lean.pt "${RIDES[@]:0:11}" &
gen 3 tr_mse_s600_s3pin_60s $CK_MSE.lean.pt "${RIDES[@]:11}" &
wait
for t in notn mse; do say "$t files=$(ls $A/out/long/tr_${t}_s600_s3pin_60s/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"; done
say "ROLLOUTS DONE"
V=$A/out/vid_s600run_60s; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 3 --out $V/s600run_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 10 --sink 9 | no TN, MSE ODE at s600; refs at s800" \
      --pt $A/out/long/tr_notn_s600_s3pin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_mse_s600_s3pin_60s/${c}_TRUE_s0_long.pt \
           $A/out/long/tr_r1d_s800_s3pin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_nog_s800_s3pin_60s/${c}_TRUE_s0_long.pt \
           $A/out/long/tr_nocarn_s800_s3pin_60s/${c}_TRUE_s0_long.pt \
      --labels "No TN s600" "MSE ODE init s600" "Run 1d s800 (full recipe)" "No G s800" "No CARN s800" 2>&1 | grep -E '^\[vid\] done|Error|Traceback' ) &
  g=$(( (g + 1) % 4 )); [ $g -eq 0 ] && wait
done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
