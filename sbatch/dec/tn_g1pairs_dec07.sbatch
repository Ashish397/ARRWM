#!/bin/bash
# Dec-07 CARN pair re-test (analysis only, 1 node). The Dec-05 local G1 test generated chunk 2 of the 2-real-chunk rollout
# under command F while the 3-real-chunk rollout had the REAL chunk 2 (recorded, often near-stationary action), so the two
# rollouts were offset in position from chunk 3 on. Here both variants are generated on the same hardware:
#   final_F_fixed : k=3 and k=2 with --real-seed-actions (chunk 2 of the k=2 rollout uses the ride's recorded action)
#   final_F_old   : same k=3 rollouts + k=2 under command F at chunk 2 (the Dec-05 design), for a same-hardware before/after
# Paper model (August no_gan rolling step 1000), 32 panel contexts x 4 noise seeds, generated chunks up to index 14, rung0 kept.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-g1pairs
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache
cd $A/code
J=$SLURM_JOB_ID
CK=$A/ckpt/paper_s1000.lean.pt
OUT=$A/out/g1
say() { echo "[TN-G1 $(date -u +%FT%TZ) j$J] $*"; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} contexts=${#CTX[@]}"
gen() {  # $1 tag, $2 seed-chunks, $3 extra flag
  local pids=() g sub
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g $PY gen_latents.py --ckpt $CK --tag $1 --carn-commit auto --seed-chunks $2 --last-chunk 14 \
        --seeds 0 1 2 3 --action F --contexts "${sub[@]}" --rung0 $3 --out $OUT 2>&1 \
        | grep -E "^\[gen\] [a-z]|Error|Traceback" | sed "s/^/[g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  say "done $1 k=$2 $3 files=$(ls $OUT/$1/*_k$2.pt 2>/dev/null | wc -l)"
}
gen final_F_fixed 3 --real-seed-actions
gen final_F_fixed 2 --real-seed-actions
gen final_F_old 2 ""
mkdir -p $OUT/final_F_old; cp -n $OUT/final_F_fixed/*_k3.pt $OUT/final_F_old/
for t in final_F_fixed final_F_old; do
  say "=== analyse_g1 $t"; $PY analyse_g1.py $OUT/$t 2>&1 | grep -v Warn | tee $A/out/g1_$t.txt
  cp g1_summary.json $A/out/g1_summary_$t.json
done
say "ALL DONE"
