#!/bin/bash
# Dec-07 analysis job (1 node, inference only): CWP (warm CARN, preserve_moments off; evaluated with --carn-no-preserve)
# and REP (August recipe replicate = noise floor) at rolling step 400
# vs the August TN-on step-400 rollouts (roll400_aug_tn) and CARN-A (roll400_carnA), same 32 contexts / noise, all on Isambard.
# Makes the lean copies first. Submit with --export=ALL,CWP_JOB=<id>,REP_JOB=<id> and afterok on both training jobs.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-eval-cwprep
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
L=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache
cd $A/code
J=$SLURM_JOB_ID
say() { echo "[TN-EVAL $(date -u +%FT%TZ) j$J] $*"; }
LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
CWF=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_carnwarm_nopreserve_branch200_gbs16_dec07/dmd10k_phase3_rolling_definitive_4n_no_gan_carnwarm_nopreserve_branch200_gbs16_dec07_j${CWP_JOB:?}/phase1_step0000400.pt
CNIF=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_replicate_branch200_gbs16_dec07/dmd10k_phase3_rolling_definitive_4n_no_gan_replicate_branch200_gbs16_dec07_j${REP_JOB:?}/phase1_step0000400.pt
for f in $CWF $CNIF; do
  [ -s "$f" ] || { say "missing $f"; exit 1; }
  [ -s "$f.lean.pt" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$f" 2>&1 | tail -1
  [ -s "$f.lean.pt" ] || { say "lean failed for $f"; exit 1; }
done
declare -A CK=([roll400_cwp]=$CWF.lean.pt [roll400_rep]=$CNIF.lean.pt)
declare -A SEAM=()
declare -A CC=([roll400_cwp]=auto [roll400_rep]=auto)
declare -A NP=([roll400_cwp]=--carn-no-preserve)
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} contexts=${#CTX[@]}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

run_tag() {  # $1 tag ; 4 processes, contexts split by index mod 4
  local tag=$1 g pids=() sub
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "${CK[$tag]}" --tag $tag --contexts "${sub[@]}" \
        --action F --seed 0 --last-chunk 82 --seam-affine "${SEAM[$tag]:-0}" --carn-commit "${CC[$tag]}" ${NP[$tag]:-} --out $A/out/long 2>&1 \
        | grep -E "^\[long\]|Error|Traceback|seam affine ON|CARN reverse_noiser" | sed "s/^/[g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  local n; n=$(ls $A/out/long/$tag/*_long.pt 2>/dev/null | wc -l)
  say "TAG_DONE $tag files=$n"
}
paired() { $PY paired_long.py $A/out/long/$1 $A/out/long/$2 2>&1 | tee -a $A/out/paired_${2}_vs_${1}.txt; }
stats() { $PY analyse_long.py $A/out/long/$1 ${2:-} 2>&1 | grep -v Warn | tee -a $A/out/stats_${1}${2:+_$2}.txt; }
[ -d $A/out/long/roll400_aug_tn ] || { say "missing roll400_aug_tn reference rollouts"; exit 1; }
for tag in roll400_cwp roll400_rep; do run_tag $tag; done
for tag in roll400_cwp roll400_rep; do stats $tag; stats $tag raw; paired roll400_aug_tn $tag; done
paired roll400_rep roll400_cwp; paired roll400_cw roll400_cwp
for t in roll400_e1_notn roll400_carnA roll400_cw roll400_cni; do paired roll400_rep $t; done
say "ALL DONE"
