#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-sheets
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache
cd $A/code; O=$A/out/sep31_sheets
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
for g in 0 1 2 3; do sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
  ( sleep $((g * 15)); CUDA_VISIBLE_DEVICES=$g $PY pair_contact_sheets.py $A/out/g1/sep31_g3w $O --contexts "${sub[@]}" 2>&1 | grep -E "^\[sheet\]|Error|Traceback" ) &
done; wait; ls $O | wc -l
