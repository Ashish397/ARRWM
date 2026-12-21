#!/bin/bash
# Dec-07 direction 2 (user: "we try both directions"): commit-time removal of the measured per-step causal-drift signature on the
# FROZEN paper model (rolling step 1000), inference only, 1 node. gen_long.py --spec-commit=-0.07,-0.055 (remove up to 7% of the
# 2-4 px and 5.5% of the 4-8 px pixel energy per commit) with --spec-guard seed (only remove, and only while the chunk is above
# the real seed's level, both measured on standalone chunk decodes). 60 s rollouts, 32 contexts, command F, seed 0, frame-locked
# noise -> paired drift/contrast/texture and band test vs the paper model's own rollouts (out/long/paper_seam0, same noise).
# Usage: sbatch [--export=ALL,SPEC=-0.07,STRENGTH=1.0,TAG=paper_spec,SPEC_CK=<lean ckpt>,SPEC_REF=<rollout tag>] tn_eval_spec_dec07.sbatch
# (commas inside SPEC split the --export list: use a single band value, or set SPEC in the environment before sbatch)
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-eval-spec
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:45:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out

set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache
cd $A/code
J=$SLURM_JOB_ID
SPEC=${SPEC:--0.07,-0.055}; STRENGTH=${STRENGTH:-1.0}; TAG=${TAG:-paper_spec}; REF=${SPEC_REF:-paper_seam0}
CK=${SPEC_CK:-$A/ckpt/paper_s1000.lean.pt}   # Dec-07: SPEC_CK / SPEC_REF let the same correction run on other models
say() { echo "[TN-EVAL-SPEC $(date -u +%FT%TZ) j$J] $*"; }
[ -s $CK ] || { say "missing $CK"; exit 1; }
[ -d $A/out/long/$REF ] || { say "missing reference rollouts $REF"; exit 1; }
[ -e $A/out/long/$TAG ] && { say "output tag $TAG exists already; choose a new TAG"; exit 1; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} contexts=${#CTX[@]} spec=[$SPEC] strength=$STRENGTH tag=$TAG"
pids=()
for g in 0 1 2 3; do
  sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
  ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt $CK --tag $TAG --contexts "${sub[@]}" \
      --action F --seed 0 --last-chunk 82 --carn-commit auto --spec-commit=$SPEC --spec-strength $STRENGTH --spec-guard seed \
      --out $A/out/long 2>&1 | grep --line-buffered -E "^\[long\]|Error|Traceback" | sed -u "s/^/[g$g] /"
    CUDA_VISIBLE_DEVICES=$g $PY band_spectrum.py --long-dir $A/out/long/$TAG --contexts "${sub[@]}" --out $A/out/bands/${TAG}__g$g.pt 2>&1 \
      | grep --line-buffered -E "^\[bands\] done|Error|Traceback" | sed -u "s/^/[g$g] /" ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
say "TAG_DONE $TAG files=$(ls $A/out/long/$TAG/*_long.pt 2>/dev/null | wc -l)"
$PY analyse_long.py $A/out/long/$TAG 2>&1 | grep -v Warn | tee $A/out/stats_${TAG}.txt
$PY paired_long.py $A/out/long/$REF $A/out/long/$TAG 2>&1 | tee $A/out/paired_${TAG}_vs_${REF}.txt
$PY band_summary.py $A/out/bands $TAG --pair $TAG $REF 2>&1 | grep -v Skipping | tee $A/out/bands_${TAG}_vs_${REF}.txt
say "ALL DONE"
