#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-nopin
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-15 (user: "show these four videos but generated without the frame pinning"): the step-1000 60-s eval of run 1d,
# no CARN and no G regenerated WITHOUT pinning (as trained: --seed-chunks 3 --kv-chunks 7 --sink 0), same 17 face-clear
# held-out rides, TRUE actions, 60 s. Videos REAL | 1d | no CARN | no G.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
say() { echo "[TN-NOPIN $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
EX="fb-green-20240319135623|fb-plaza-20240304015256|fb-green-20240417121604|fb-residential-20240405021047|fb-campus-20240315080830"
RIDES=($(python3 -c "import json; print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))" | tr ' ' '\n' | grep -v -E "$EX"))
say "${#RIDES[@]} rides"
L=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n
declare -A CK=([r1d]=$(r1d_ckpt 1000).lean.pt
  [nocarn]=${L}_R1d_NOCARN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOCARN_dec15_j9424212/phase1_step0001000.pt.lean.pt
  [nog]=${L}_R1d_NOG_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOG_dec15_j9423735/phase1_step0001000.pt.lean.pt)
for m in r1d nocarn nog; do [ -s ${CK[$m]} ] || { say "missing ${CK[$m]}"; exit 1; }; done
NOPIN="--seed-chunks 3 --kv-chunks 7 --sink 0"
ITEMS=(); for m in r1d nocarn nog; do for r in "${RIDES[@]}"; do ITEMS+=("$m $r"); done; done
per=$(( (${#ITEMS[@]} + 3) / 4 ))
for g in 0 1 2 3; do
  ( lo=$((g * per)); hi=$((lo + per)); [ $hi -gt ${#ITEMS[@]} ] && hi=${#ITEMS[@]}; key=""; rides=()
    run() { [ ${#rides[@]} -eq 0 ] && return
      CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt ${CK[$key]} --tag tr_${key}_s1000_nopin_60s \
        --contexts "${rides[@]}" --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $NOPIN 2>&1 \
        | grep --line-buffered -E "^\[long\].*(chunks|sink)|Error|Traceback" | sed -u "s/^/[gpu$g $key] /"; }
    for ((i = lo; i < hi; i++)); do set -- ${ITEMS[$i]}
      if [ "$1" != "$key" ]; then run; key=$1; rides=(); fi; rides+=("$2"); done; run ) &
done; wait
for m in r1d nocarn nog; do say "$m files=$(ls $A/out/long/tr_${m}_s1000_nopin_60s/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"; done
say "ROLLOUTS DONE"
V=$A/out/vid_nopin_s1000_60s; mkdir -p $V; g=0
for c in "${RIDES[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/nopin_s1000_$c.mp4 \
      --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (NO pinning) | step 1000" \
      --pt $A/out/long/tr_r1d_s1000_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_nocarn_s1000_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_nog_s1000_nopin_60s/${c}_TRUE_s0_long.pt \
      --labels "Run 1d s1000, no pinning" "No CARN s1000, no pinning" "No G s1000, no pinning" 2>&1 | grep -E '^\[vid\] done|Error|Traceback' ) &
  g=$(( (g + 1) % 4 )); [ $g -eq 0 ] && wait
done; wait
say "ALL DONE $V ($(ls $V/*.mp4 2>/dev/null | wc -l) videos)"
