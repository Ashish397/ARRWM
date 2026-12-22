#!/bin/bash
# Dec-08 DIRECT test: has CARN learned the per-step drift signature? (analysis only, 1 node)
# For each G: apply G (full strength, chunk by chunk, as at commit) to the k2 rollouts of the G3W pairs (out/g1/pairs400_g3w,
# 32 contexts x 4 seeds, chunks 3-14), keep k3 unchanged, and re-measure the per-step signature (drift_signature.py:
# pose-aligned decoded frames, brightness/contrast/saturation/colour/sharpness/bands; drift_sig_summary.py context bootstrap).
# Compare with the uncorrected G3W signature (driftsig_summary_g3w_jnt115-g3wpairs.txt): learned => starred entries vanish.
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-gsig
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
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache OMP_NUM_THREADS=16
export CARN_FN_PATH=$A/code/carnv3/forward_noiser.py
cd $A/code; J=$SLURM_JOB_ID
say() { echo "[TN-GSIG $(date -u +%FT%TZ) j$J] $*"; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
declare -A GS=( [cs4G]=$A/ckpt/g3w_s400_with_cs4G.lean.pt [constG]=$A/ckpt/constG_g3w_pairs.pt )
say "start node=${SLURM_JOB_NODELIST:-?}"
for name in cs4G constG; do
  [ -s "${GS[$name]}" ] || { say "missing ${GS[$name]}"; exit 1; }
  P=$A/out/g1/pairs400_g3w_${name}_j$J
  CUDA_VISIBLE_DEVICES=0 $PY apply_g_to_pairs.py --pairs $A/out/g1/pairs400_g3w --g ${GS[$name]} --out $P 2>&1 | grep -E "^\[applyG\]|Error|Traceback"
  S=$A/out/driftsig_g3w_${name}_j$J; mkdir -p $S
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( sleep $((g * 15)); CUDA_VISIBLE_DEVICES=$g $PY drift_signature.py $P $S "${sub[@]}" --g1 --seeds 0 1 2 3 --no-crops \
        --rows-name rows_g$g.json 2>&1 | grep --line-buffered -E "Error|Traceback" | sed -u "s/^/[g$g $name] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  $PY drift_sig_summary.py $S 2>&1 | tee $A/out/driftsig_summary_g3w_${name}_j$J.txt | sed -n "1,2p"
  say "signature done $name"
done
say "ALL DONE"
