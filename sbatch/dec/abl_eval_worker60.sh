#!/bin/bash
# Dec-15 multi-node ablation eval worker (user: "Put in the 800 step eval and 1000 step eval on both so that the multiple
# nodes can quickly do the eval"). One srun task per node (SLURM_PROCID, SLURM_NTASKS), 4 GPUs each.
#   bash abl_eval_worker.sh lean|gen|vid
# Models: run 1d, no CARN, no G at steps $STEPS (default "800 1000"); 22 held-out rides (bundles/abl60_dec15_index.json);
# default pinned inference (--seed-chunks 3 --kv-chunks 10 --sink 9); TRUE actions; 60 s (user: "MAKE SURE THE VIDEOS ARE A MINUTE LONG"). Videos REAL | 1d | no CARN | no G.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
PH=$1; P=${SLURM_PROCID:-0}; NT=${SLURM_NTASKS:-1}; NG=$((NT * 4))
STEPS=(${STEPS:-800 1000})
cd $A/code
say() { echo "[ABL-EVAL $(date -u +%FT%TZ) $(hostname) task$P $PH] $*"; }
RIDES=($(python3 -c "import json; print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
ck() {  # model step -> full checkpoint path
  local sp; sp=$(printf %07d $2)
  case $1 in
    r1d) r1d_ckpt $2 ;;
    nocarn) echo $LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOCARN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOCARN_dec15_j9424212/phase1_step$sp.pt ;;
    nog) echo $LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOG_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOG_dec15_j9423735/phase1_step$sp.pt ;;
  esac; }
MODELS=(r1d nocarn nog)
PIN="--seed-chunks 3 --kv-chunks 10 --sink 9"
case $PH in
lean)
  CKS=(); for s in "${STEPS[@]}"; do for m in "${MODELS[@]}"; do CKS+=("$(ck $m $s)"); done; done
  for ((i = P; i < ${#CKS[@]}; i += NT)); do c=${CKS[$i]}
    if [ -s "$c.lean.pt" ]; then say "lean exists $(basename $(dirname $c))/$(basename $c)"; continue; fi
    [ -s "$c" ] || { say "MISSING $c"; continue; }
    $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$c" 2>&1 | tail -1
    [ -s "$c.lean.pt" ] && say "lean made $c" || say "LEAN FAILED $c"
  done ;;
gen)
  ITEMS=(); for s in "${STEPS[@]}"; do for m in "${MODELS[@]}"; do for r in "${RIDES[@]}"; do ITEMS+=("$s $m $r"); done; done; done
  per=$(( (${#ITEMS[@]} + NG - 1) / NG ))
  for l in 0 1 2 3; do g=$((P * 4 + l))
    ( lo=$((g * per)); hi=$((lo + per)); [ $hi -gt ${#ITEMS[@]} ] && hi=${#ITEMS[@]}
      key=""; rides=()
      run() { [ ${#rides[@]} -eq 0 ] && return; set -- $key
        CUDA_VISIBLE_DEVICES=$l ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $(ck $2 $1).lean.pt --tag tr_${2}_s${1}_s3pin_60s \
          --contexts "${rides[@]}" --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long $PIN 2>&1 \
          | grep --line-buffered -E "^\[long\].*chunks|Error|Traceback" | sed -u "s/^/[gpu$g ${2}_s$1] /"; }
      for ((i = lo; i < hi; i++)); do set -- ${ITEMS[$i]}
        if [ "$1 $2" != "$key" ]; then run; key="$1 $2"; rides=(); fi; rides+=("$3"); done; run ) &
  done; wait
  say "gen done" ;;
vid)
  VI=(); for s in "${STEPS[@]}"; do for r in "${RIDES[@]}"; do VI+=("$s $r"); done; done
  for l in 0 1 2 3; do g=$((P * 4 + l))
    ( for ((i = g; i < ${#VI[@]}; i += NG)); do set -- ${VI[$i]}; s=$1 c=$2; V=$A/out/vid_abl60_s$s; mkdir -p $V
        CUDA_VISIBLE_DEVICES=$l $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 2 --out $V/abl_s${s}_$c.mp4 \
          --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 10 --sink 9 | step $s" \
          --pt $A/out/long/tr_r1d_s${s}_s3pin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_nocarn_s${s}_s3pin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_nog_s${s}_s3pin_60s/${c}_TRUE_s0_long.pt \
          --labels "Run 1d s$s (full recipe)" "No CARN s$s" "No G (F only) s$s" 2>&1 | grep -E '^\[vid\] done|Error|Traceback'
      done ) &
  done; wait
  say "vid done" ;;
esac
