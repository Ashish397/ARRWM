#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-evalr4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:45:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-13: RUN 4 copy (R2DIR = run-4 dir). Dec-12 run-2 checkpoint eval on the new scene-stratified eval set (analysis/bundles/evalset_dec12_index.json, 28 rides:
# 19 FrodoBots across 7 scenes incl. Wuhan/Manila + 3 Ego4D + 3 Sekai + 3 SpatialVID; face-reviewed; held out of run 2).
# Models at the same step STEP: run 2 (j$R2J run dir) | run 1 (j9293584) | the KL ODE start (shared by both).
# Protocol as tn_eval_r1_dec12: RANDSEG (8-chunk = 6 s random commands, seed 0, identical for all models), 60 s, CARN off.
#   sbatch --export=ALL,STEP=200,R2DIR=<run-2 run dir> tn_eval_es_dec12.sbatch
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/evalset_dec12_index.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
say() { echo "[TN-EVALES $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
S7=$(printf %07d $STEP)
R1=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n/dmd10k_phase3_pureroll_asdesigned_dec11_4n_j9293584/phase1_step$S7.pt
R2=$R2DIR/phase1_step$S7.pt
INIT=$A/ckpt/ode400_init.lean.pt
cd $A/code
for f in "$R1" "$R2"; do
  [ -s "$f.lean.pt" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$f" 2>&1 | tail -1
  [ -s "$f.lean.pt" ] || { say "no lean $f.lean.pt"; exit 1; }
done
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
TI=es_init; T1=es_r1_s$STEP; T2=es_r4_s$STEP
for spec in "$T2:$R2.lean.pt" "$T1:$R1.lean.pt" "$TI:$INIT"; do
  TAG=${spec%%:*}; CK=${spec#*:}
  if [ "$(ls $A/out/long/$TAG/*_long.pt 2>/dev/null | wc -l)" -ge ${#CTX[@]} ]; then say "$TAG exists"; continue; fi
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "$CK" --tag $TAG --contexts "${sub[@]}" --action RANDSEG \
        --seg-len 8 --seed 0 --last-chunk 82 --carn-commit off --out $A/out/long 2>&1 \
        | grep --line-buffered -E "^\[long\]|Error|Traceback" | sed -u "s/^/[$TAG g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  say "$TAG files=$(ls $A/out/long/$TAG/*_long.pt 2>/dev/null | wc -l)"
  $PY analyse_long.py $A/out/long/$TAG 2>&1 | grep -v Warn > $A/out/stats_${TAG}.txt
done
$PY paired_long.py $A/out/long/$T2 $A/out/long/$T1 > $A/out/paired_${T2}_vs_${T1}.txt 2>&1
$PY paired_long.py $A/out/long/$T2 $A/out/long/$TI > $A/out/paired_${T2}_vs_${TI}.txt 2>&1
O=$A/out/vid_esr4_s$STEP; mkdir -p $O
VC=(fb-green-20240319135623 fb-plaza-20240304015256 fb-campus-20240315080830 fb-residential-20240328053605 fb-street-20240322202353 fb-urban_other-20240502010603 fb-indoor-20240312072506 ego4d-bristol-05 sekai-walk-03)
g=0; for c in "${VC[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --randseg-seed 0 --out $O/esr4_s${STEP}_$c.mp4 \
      --pt $A/out/long/$TI/${c}_RANDSEG_s0_long.pt $A/out/long/$T1/${c}_RANDSEG_s0_long.pt $A/out/long/$T2/${c}_RANDSEG_s0_long.pt \
      --labels "KL ODE start" "Run 1 step $STEP" "Run 4 step $STEP" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait
say "VIDEOS DONE"
mkdir -p $A/out/af_es; cd $A/rec
for T in $T2 $T1 $TI; do
  [ -s $A/out/af_es/af_${T}_g0.csv ] && continue
  for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY action_follow.py $A/out/af_es/af_${T}_g$g.csv $g 4 $T 2>&1 | grep -v Warn & done; wait
done
say "ALL DONE"
