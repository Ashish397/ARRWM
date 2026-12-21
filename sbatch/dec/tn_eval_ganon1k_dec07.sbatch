#!/bin/bash
# Dec-07 analysis job (1 node, inference only): is the GAN (with its working CARN) good for long videos, and does the
# trained CARN commit correction help a model trained with it? GAN-on recovery_base rolling step 1000 (the panel ours_recovery_base checkpoint; CARN trained, GAN on) with
# the CARN commit ON (as trained) and OFF, 60 s TN-statistics rollouts on the same 32 contexts / noise as the existing
# paper_seam0 (GAN off, CARN inert, same recipe otherwise) = paper model step 1000 rollouts (paper_seam0) made on Isambard by tn-eval 9124149.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-eval-gan1k
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out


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
 [ganon1000_carnon]=$A/ckpt/ganon_recovery_s1000.lean.pt
 [ganon1000_carnoff]=$A/ckpt/ganon_recovery_s1000.lean.pt
)
declare -A SEAM=()
declare -A CC=([ganon1000_carnon]=auto [ganon1000_carnoff]=off)
for t in "${!CK[@]}"; do [ -s "${CK[$t]}" ] || { say "missing checkpoint for $t: ${CK[$t]}"; exit 1; }; done
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} contexts=${#CTX[@]}"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

run_tag() {  # $1 tag ; 4 processes, contexts split by index mod 4
  local tag=$1 g pids=() sub
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "${CK[$tag]}" --tag $tag --contexts "${sub[@]}" \
        --action F --seed 0 --last-chunk 82 --seam-affine "${SEAM[$tag]:-0}" --carn-commit "${CC[$tag]}" --out $A/out/long 2>&1 \
        | grep -E "^\[long\]|Error|Traceback|seam affine ON|CARN reverse_noiser" | sed "s/^/[g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  local n; n=$(ls $A/out/long/$tag/*_long.pt 2>/dev/null | wc -l)
  say "TAG_DONE $tag files=$n"
}
paired() { $PY paired_long.py $A/out/long/$1 $A/out/long/$2 2>&1 | tee -a $A/out/paired_${2}_vs_${1}.txt; }
stats() { $PY analyse_long.py $A/out/long/$1 ${2:-} 2>&1 | grep -v Warn | tee -a $A/out/stats_${1}${2:+_$2}.txt; }

[ -d $A/out/long/paper_seam0 ] || { say "missing paper_seam0 reference rollouts"; exit 1; }
for tag in ganon1000_carnon ganon1000_carnoff; do run_tag $tag; done
stats ganon1000_carnon; stats ganon1000_carnoff; stats ganon1000_carnon raw
paired paper_seam0 ganon1000_carnon; paired ganon1000_carnon ganon1000_carnoff
$PY paired_long.py $A/out/long/ganon1000_carnoff $A/out/long/ganon1000_carnon raw 2>&1 | tee -a $A/out/paired_ganon1000_carnon_vs_carnoff_raw.txt
say "ALL DONE"
