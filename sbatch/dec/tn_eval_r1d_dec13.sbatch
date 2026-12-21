#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-evalr1d
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-13 RUN 1d (normalised TN, lambda 0.1; = run 1c otherwise) step-STEP check. Copy of tn_eval_r1c_dec13.sbatch. Rule (user, for 1c): "if it looks more like run 4 than run 1 at step 600 can you cancel it after it gets
# the checkpoint"). Same protocol as tn_eval_r4_dec13 (28 held-out contexts, RANDSEG 8-chunk random commands seed 0,
# 60 s, CARN off) + videos KL ODE | run 1 | run 4 | run 1d (decode_video, commands burned in) + late-frame judge
# (ride-to-ride similarity at 30-45 s; run 1 s600 0.67, run 4 s600 0.81). Run 1 / run 4 / init rollouts are reused.
#   sbatch --export=ALL,STEP=600 tn_eval_r1d_dec13.sbatch
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/evalset_dec12_index.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
export TORCH_HOME=/scratch/u6ye/as1748.u6ye/torch_home
say() { echo "[TN-EVALR1D $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
S7=$(printf %07d $STEP)
RC=${RUNDIR:-$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d3_dec13/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d3_dec13_j9353519}/phase1_step$S7.pt
cd $A/code
[ -s "$RC.lean.pt" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$RC" 2>&1 | tail -1
[ -s "$RC.lean.pt" ] || { say "no lean $RC.lean.pt"; exit 1; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
TI=es_init; T1=es_r1_s${CMPSTEP:-$STEP}; T4=es_r4_s${CMPSTEP:-$STEP}; TC=es_r1d_s$STEP
for T in $TI $T1 $T4; do [ "$(ls $A/out/long/$T/*_long.pt 2>/dev/null | wc -l)" -ge ${#CTX[@]} ] || say "WARNING: $T incomplete"; done
if [ "$(ls $A/out/long/$TC/*_long.pt 2>/dev/null | wc -l)" -lt ${#CTX[@]} ]; then
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "$RC.lean.pt" --tag $TC --contexts "${sub[@]}" --action RANDSEG \
        --seg-len 8 --seed 0 --last-chunk 82 --carn-commit off --out $A/out/long 2>&1 \
        | grep --line-buffered -E "^\[long\]|Error|Traceback" | sed -u "s/^/[$TC g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
fi
say "$TC files=$(ls $A/out/long/$TC/*_long.pt 2>/dev/null | wc -l)"
$PY analyse_long.py $A/out/long/$TC 2>&1 | grep -v Warn > $A/out/stats_${TC}.txt
$PY paired_long.py $A/out/long/$TC $A/out/long/$T1 > $A/out/paired_${TC}_vs_${T1}.txt 2>&1
$PY paired_long.py $A/out/long/$TC $A/out/long/$T4 > $A/out/paired_${TC}_vs_${T4}.txt 2>&1
# late-frame judge: ride-to-ride similarity (collapse) + own-scene retrieval, same frozen features as the run-4 investigation
( for T in $TC $T1 $T4; do [ -s $A/out/judge_r4/judge_$T.pt ] || CUDA_VISIBLE_DEVICES=0 $PY judge_frames.py score $A/out/judge_r4 $T 2>&1 | grep -E "judge|Error|Traceback"; done ) &
JP=$!
O=$A/out/vid_esr1d_s$STEP; mkdir -p $O
VC=(fb-green-20240319135623 fb-plaza-20240304015256 fb-campus-20240315080830 fb-residential-20240328053605 fb-street-20240322202353 fb-urban_other-20240502010603 fb-indoor-20240312072506 ego4d-bristol-05 sekai-walk-03)
g=1; for c in "${VC[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$g $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --randseg-seed 0 --out $O/esr1d_s${STEP}_$c.mp4 \
      --pt $A/out/long/$TI/${c}_RANDSEG_s0_long.pt $A/out/long/$T1/${c}_RANDSEG_s0_long.pt $A/out/long/$T4/${c}_RANDSEG_s0_long.pt $A/out/long/$TC/${c}_RANDSEG_s0_long.pt \
      --labels "KL ODE start" "Run 1 step ${CMPSTEP:-$STEP}" "Run 4 step ${CMPSTEP:-$STEP}" "Run 1d step $STEP" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $g -eq 4 ] && { wait $(jobs -p | grep -v "^$JP$") 2>/dev/null; g=1; }
done; wait
say "VIDEOS DONE"
$PY judge_summary.py $A/out/judge_r4 $TI $T1 $T4 $TC real 2>&1 | grep -v -i warn
mkdir -p $A/out/af_es; cd $A/rec
if [ ! -s $A/out/af_es/af_${TC}_g0.csv ]; then
  for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY action_follow.py $A/out/af_es/af_${TC}_g$g.csv $g 4 $TC 2>&1 | grep -v Warn & done; wait
fi
say "ALL DONE"
