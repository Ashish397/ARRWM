#!/bin/bash
# Dec-07 causal-drift signature on ALL CARN pairs (analysis only, 1 node): out/g1/final_F_fixed = paper model s1000, 32 contexts
# x 4 noise seeds, k3 (3 real seed chunks) vs k2 (2 real seed chunks, chunk 2 with the ride's recorded action), same noise.
# drift_signature.py decodes both streams, aligns each k2 frame to k3 (ECC homography), drops frames with NCC < 0.85, and
# measures k2-minus-k3 statistics on each frame's own pixels over the matched region. Summary with context bootstrap.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-driftsig
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:15:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out

set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache OMP_NUM_THREADS=16
cd $A/code
J=$SLURM_JOB_ID
OUT=$A/out/driftsig; mkdir -p $OUT
say() { echo "[TN-DRIFTSIG $(date -u +%FT%TZ) j$J] $*"; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} contexts=${#CTX[@]}"
pids=()
for g in 0 1 2 3; do
  sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
  ( CUDA_VISIBLE_DEVICES=$g $PY drift_signature.py $A/out/g1/final_F_fixed $OUT "${sub[@]}" --g1 --seeds 0 1 2 3 --no-crops \
      --rows-name rows_g$g.json 2>&1 | grep --line-buffered -E "^\[sig\]|Error|Traceback" | sed -u "s/^/[g$g] /" ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
say "measure done"
$PY drift_sig_summary.py $OUT 2>&1 | tee $A/out/driftsig_summary_j$J.txt
say "ALL DONE"
