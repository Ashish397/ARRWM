#!/bin/bash
# Dec-08 brightness + flicker on existing 60 s rollouts (analysis only, 1 node): luma_flicker.py decodes each rollout as one
# stream and records per-chunk mean luma, luma std, |dY| and |d2Y| (frame jitter) vs the real seed; luma_summary.py pairs tags.
# Usage: sbatch --export=ALL,LUMA_TAGS="roll400_g3w_cs4G roll400_g3w roll400_rep" tn_luma_dec08.sbatch
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-luma
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache OMP_NUM_THREADS=16
cd $A/code; J=$SLURM_JOB_ID; O=$A/out/luma; mkdir -p $O
say() { echo "[TN-LUMA $(date -u +%FT%TZ) j$J] $*"; }
TAGS=(${LUMA_TAGS:?})
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} tags=${TAGS[*]}"
for t in "${TAGS[@]}"; do [ -d $A/out/long/$t ] || { say "missing $t"; exit 1; }; done
pids=()
for g in 0 1 2 3; do
  sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
  ( sleep $((g * 20)); for t in "${TAGS[@]}"; do CUDA_VISIBLE_DEVICES=$g $PY luma_flicker.py --long-dir $A/out/long/$t --contexts "${sub[@]}" \
        --out $O/${t}__g$g.pt 2>&1 | grep --line-buffered -E "^\[luma\] done|Error|Traceback" | sed -u "s/^/[g$g $t] /"; done ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
for t in "${TAGS[@]:1}"; do $PY luma_summary.py $O ${TAGS[0]} $t 2>&1 | tee $O/summary_${TAGS[0]}_vs_${t}_j$J.txt; done
say "ALL DONE"
