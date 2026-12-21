#!/bin/bash
# Dec-06 analysis job (user: "from now on just do it on the isambard"): 60 s TN-statistics rollouts of several
# checkpoints on ONE node (4 GPUs in parallel, contexts split 4 ways), all on the same hardware so comparisons are paired,
# then the analysis on the node. Inference only, no training.
# Order (most wanted first): CARN-A vs August rolling step 400, then E1, then the paper model with the seam-affine
# inference anchor at 0 / 0.5 / 0.25. Paired comparisons are written as soon as their two models exist.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out

set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
L=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache
cd $A/code
J=$SLURM_JOB_ID
say() { echo "[TN-EVAL $(date -u +%FT%TZ) j$J] $*"; }
declare -A CK=(
 [roll400_aug_tn]=$A/ckpt/aug_roll_s400.lean.pt
 [roll400_carnA]=$L/dmd10k_phase3_rolling_definitive_4n_no_gan_carnfix_branch200_gbs16_dec06/dmd10k_phase3_rolling_definitive_4n_no_gan_carnfix_branch200_gbs16_dec06_j9116864/phase1_step0000400.pt.lean.pt
 [roll400_e1_notn]=$L/dmd10k_phase3_rolling_definitive_4n_no_gan_notn_branch200_gbs16_dec05/dmd10k_phase3_rolling_definitive_4n_no_gan_notn_branch200_gbs16_dec05_j9113008/phase1_step0000400.pt.lean.pt
 [paper_seam0]=$A/ckpt/paper_s1000.lean.pt
 [paper_seam05]=$A/ckpt/paper_s1000.lean.pt
 [paper_seam025]=$A/ckpt/paper_s1000.lean.pt
)
declare -A SEAM=([paper_seam05]=0.5 [paper_seam025]=0.25)
for t in "${!CK[@]}"; do [ -s "${CK[$t]}" ] || { say "missing checkpoint for $t: ${CK[$t]}"; exit 1; }; done
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} contexts=${#CTX[@]}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

run_tag() {  # $1 tag ; 4 processes, contexts split by index mod 4
  local tag=$1 g pids=() sub
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "${CK[$tag]}" --tag $tag --contexts "${sub[@]}" \
        --action F --seed 0 --last-chunk 82 --seam-affine "${SEAM[$tag]:-0}" --out $A/out/long 2>&1 \
        | grep -E "^\[long\]|Error|Traceback|seam affine ON|CARN reverse_noiser" | sed "s/^/[g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  local n; n=$(ls $A/out/long/$tag/*_long.pt 2>/dev/null | wc -l)
  say "TAG_DONE $tag files=$n"
}
paired() { $PY paired_long.py $A/out/long/$1 $A/out/long/$2 2>&1 | tee -a $A/out/paired_${2}_vs_${1}.txt; }
stats() { $PY analyse_long.py $A/out/long/$1 ${2:-} 2>&1 | grep -v Warn | tee -a $A/out/stats_${1}${2:+_$2}.txt; }

for tag in roll400_aug_tn roll400_carnA; do run_tag $tag; done
stats roll400_aug_tn; stats roll400_carnA; stats roll400_carnA raw; paired roll400_aug_tn roll400_carnA
run_tag roll400_e1_notn; stats roll400_e1_notn; paired roll400_aug_tn roll400_e1_notn; paired roll400_e1_notn roll400_carnA
for tag in paper_seam0 paper_seam05 paper_seam025; do run_tag $tag; done
for tag in paper_seam0 paper_seam05 paper_seam025; do stats $tag; stats $tag raw; done
paired paper_seam0 paper_seam05; paired paper_seam0 paper_seam025
for s in paper_seam05 paper_seam025; do $PY paired_long.py $A/out/long/paper_seam0 $A/out/long/$s raw 2>&1 | tee -a $A/out/paired_${s}_vs_paper_seam0_raw.txt; done
say "ALL DONE"
