#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-e64vid
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:45:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-15 eval-64 job 2: Gaussian s1000 rollouts on the 64 windows (no pinning, 60 s, TRUE actions), then all 64 videos
# REAL | 1d | no CARN | no G | no TN | Gaussian (s1000, cols 3), then LPIPS / DINOv2 drift metrics per frame.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/eval64_dec15_index.json
say() { echo "[TN-E64VID $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
RIDES=($(python3 -c "import json; print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
CK=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_GAUSS_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_GAUSS_dec15_j9440854/phase1_step0001000.pt
[ -s $CK.lean.pt ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" $CK 2>&1 | tail -1
[ -s $CK.lean.pt ] || { say "missing $CK.lean.pt"; exit 1; }
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $CK.lean.pt --tag e64_gauss_s1000 \
      --contexts "${RIDES[@]:$((g * 16)):16}" --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long \
      --seed-chunks 3 --kv-chunks 7 --sink 0 2>&1 | grep --line-buffered -E "^\[long\].*chunks [0-9]+s|Error|Traceback" | sed -u "s/^/[gauss g$g] /" ) &
done; wait
for m in r1d nocarn nog notn gauss; do say "$m files=$(ls $A/out/long/e64_${m}_s1000/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"; done
say "ROLLOUTS DONE"
V=$A/out/vid_e64_s1000; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 28 --cols 3 --out $V/e64_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | step 1000" \
      --pt $A/out/long/e64_r1d_s1000/${c}_TRUE_s0_long.pt $A/out/long/e64_nocarn_s1000/${c}_TRUE_s0_long.pt \
           $A/out/long/e64_nog_s1000/${c}_TRUE_s0_long.pt $A/out/long/e64_notn_s1000/${c}_TRUE_s0_long.pt \
           $A/out/long/e64_gauss_s1000/${c}_TRUE_s0_long.pt \
      --labels "Run 1d (full recipe)" "No CARN" "No G (F only)" "No TN" "Gaussian instead of CARN" 2>&1 | grep -E '^\[vid\] done|Error|Traceback' ) &
  g=$(( (g + 1) % 4 )); [ $g -eq 0 ] && wait
done; wait
say "VIDEOS $(ls $V/*.mp4 | wc -l)"
VS=($(ls $V/*.mp4))
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g $PY heavy_metrics.py $A/out/e64_heavy_g$g.csv $E/bin/ffmpeg "${VS[@]:$((g * 16)):16}" 2>&1 | grep -E "Error|Traceback" ) &
done; wait
say "ALL DONE"
