#!/bin/bash
# Dec-07 generic step-400 evaluation (1 node, inference only) of one rolling-branch arm against REP (roll400_rep, the August
# recipe replicate from the same parent; REP vs Aug = noise floor +-0.02):
#   lean copy of phase1_step0000400.pt -> 60 s rollouts (gen_long.py, 32 panel contexts, command F, seed 0, frame-locked noise)
#   -> TN statistics (analyse_long.py, committed + raw) -> paired drift/contrast/texture vs roll400_rep (paired_long.py)
#   -> pixel band spectrum (band_spectrum.py) + paired band summary vs roll400_rep (band_summary.py).
# Submit: sbatch --export=ALL,ARM_TAG=roll400_g3,ARM_DARM=<darm>,ARM_JOB=<train job id>[,ARM_CARN=auto|on|off][,ARM_STEP=400]
#           [,ARM_REF=roll400_rep|none][,ARM_LEAN=<existing lean ckpt instead of DARM/JOB>] \
#           --dependency=afterany:<train job id> tn_eval_arm_dec07.sbatch
# (afterany: the branch job is stopped by its own checkpoint watcher, so its exit state is not a success signal; this job
#  checks that the step-400 checkpoint exists and is complete instead.)
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-eval-arm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out

set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache
cd $A/code
J=$SLURM_JOB_ID
TAG=${ARM_TAG:?}; CARN=${ARM_CARN:-auto}; STEP=${ARM_STEP:-400}; REF=${ARM_REF:-roll400_rep}
say() { echo "[TN-EVAL-$TAG $(date -u +%FT%TZ) j$J] $*"; }
[ -e $A/out/long/$TAG ] && [ "$(ls $A/out/long/$TAG/*_long.pt 2>/dev/null | wc -l)" -ge 32 ] && { say "tag $TAG already complete; choose a new ARM_TAG"; exit 1; }
if [ -n "${ARM_LEAN:-}" ]; then
  # Dec-07: evaluate an existing lean checkpoint directly (e.g. the paper run's own step-1200 control)
  LEAN=$ARM_LEAN; [ -s "$LEAN" ] || { say "missing lean checkpoint $LEAN"; exit 1; }
else
  F=$LG/dmd10k_${ARM_DARM:?}/dmd10k_${ARM_DARM}_j${ARM_JOB:?}/phase1_step$(printf '%07d' $STEP).pt
  [ -s "$F" ] || { say "missing step-$STEP checkpoint $F (training ended early?)"; exit 1; }
  $PY -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).namelist()' "$F" || { say "checkpoint not a complete zip: $F"; exit 1; }
  [ -s "$F.lean.pt" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$F" 2>&1 | tail -1
  [ -s "$F.lean.pt" ] || { say "lean failed for $F"; exit 1; }
  LEAN=$F.lean.pt
fi
F=${LEAN%.lean.pt}
[ "$REF" = none ] || [ -d $A/out/long/$REF ] || { say "missing $REF reference rollouts"; exit 1; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} contexts=${#CTX[@]} ckpt=$LEAN carn_commit=$CARN ref=$REF"
pids=()
for g in 0 1 2 3; do
  sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
  ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "$LEAN" --tag $TAG --contexts "${sub[@]}" \
      --action F --seed 0 --last-chunk 82 --carn-commit $CARN ${ARM_NOPRESERVE:+--carn-no-preserve} ${ARM_CARN_LOWPASS:+--carn-lowpass} ${ARM_CARN_ALPHA:+--carn-alpha $ARM_CARN_ALPHA} ${ARM_CARN_CAP:+--carn-cap $ARM_CARN_CAP} ${ARM_SEED_FNOISE:+--seed-fnoise $ARM_SEED_FNOISE} ${ARM_SEED_FNOISE_LP:+--seed-fnoise-lowpass} --out $A/out/long 2>&1 \
      | grep --line-buffered -E "^\[long\]|Error|Traceback|CARN reverse_noiser" | sed -u "s/^/[g$g] /"
    CUDA_VISIBLE_DEVICES=$g $PY band_spectrum.py --long-dir $A/out/long/$TAG --contexts "${sub[@]}" --out $A/out/bands/${TAG}__g$g.pt 2>&1 \
      | grep --line-buffered -E "^\[bands\] done|Error|Traceback" | sed -u "s/^/[g$g] /" ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
say "TAG_DONE $TAG files=$(ls $A/out/long/$TAG/*_long.pt 2>/dev/null | wc -l)"
$PY analyse_long.py $A/out/long/$TAG 2>&1 | grep -v Warn | tee $A/out/stats_${TAG}.txt
$PY analyse_long.py $A/out/long/$TAG raw 2>&1 | grep -v Warn | tee $A/out/stats_${TAG}_raw.txt
if [ "$REF" != none ]; then
  $PY paired_long.py $A/out/long/$REF $A/out/long/$TAG 2>&1 | tee $A/out/paired_${TAG}_vs_${REF}.txt
  $PY band_summary.py $A/out/bands $TAG --pair $TAG $REF 2>&1 | grep -v Skipping | tee $A/out/bands_${TAG}_vs_${REF}.txt
else
  $PY band_summary.py $A/out/bands $TAG 2>&1 | grep -v Skipping | tee $A/out/bands_${TAG}.txt
fi
say "ALL DONE"
