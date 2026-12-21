#!/bin/bash
# Dec-07 pixel texture by frequency band (analysis only, 1 node, no training). Decodes the EXISTING 60 s committed latents
# (gen_long.py outputs) + the real seed through the Wan VAE and compares band power with the real seed (band_spectrum.py).
# Tags: paper_seam0 (paper model s1000), roll400_rep (Aug recipe rolled to s400 = GAN-branch reference),
#       ganon1000_carnon (GAN-on recovery_base s1000). Usage: [BAND_PAIRS="A B C D"] sbatch tn_bands_dec07.sbatch [tag ...]
#       (tags already decoded are skipped per context; pairs are A-B, C-D, ...)
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-bands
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache
cd $A/code
J=$SLURM_JOB_ID
OUT=$A/out/bands; mkdir -p $OUT
TAGS=("$@"); [ ${#TAGS[@]} -gt 0 ] || TAGS=(paper_seam0 roll400_rep ganon1000_carnon)
say() { echo "[TN-BANDS $(date -u +%FT%TZ) j$J] $*"; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} contexts=${#CTX[@]} tags=${TAGS[*]}"
pids=()
for g in 0 1 2 3; do
  sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
  ( for t in "${TAGS[@]}"; do
      CUDA_VISIBLE_DEVICES=$g $PY band_spectrum.py --long-dir $A/out/long/$t --contexts "${sub[@]}" --out $OUT/${t}__g$g.pt 2>&1 \
        | grep --line-buffered -E "^\[bands\]|Error|Traceback" | sed -u "s/^/[g$g $t] /"
    done ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
say "decode done"
PAIRS=${BAND_PAIRS:-"paper_seam0 roll400_rep ganon1000_carnon paper_seam0"}
$PY band_summary.py $OUT "${TAGS[@]}" --pair $PAIRS 2>&1 | grep -v Skipping | tee $A/out/bands_summary_j$J.txt
say "ALL DONE"
