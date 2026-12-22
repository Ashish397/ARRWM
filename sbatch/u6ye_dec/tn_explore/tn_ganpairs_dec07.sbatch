#!/bin/bash
# Dec-07 per-step causal-drift signature of the GAN model vs the no-GAN model at the same training step (analysis only, 1 node).
# For G3 (fixed GAN 1x, j9138552) and REP (August recipe replicate, j9130566), both rolling step 400 from the same parent:
#   gen_latents.py: k3 (3 real seed chunks) and k2 (2 real seed chunks, chunk 2 with the ride's recorded action), same noise,
#   32 panel contexts x 4 noise seeds, chunks to 14; then drift_signature.py (pose-aligned frames, own-pixel stats) and
#   drift_sig_summary.py (context bootstrap). The GAN-minus-base difference in the signature is what a commit-time correction
#   for GAN drift has to remove (user: "We need CARN working", GAN 1x kept).
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ganpairs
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
LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache OMP_NUM_THREADS=16
cd $A/code
J=$SLURM_JOB_ID
say() { echo "[TN-GANPAIRS $(date -u +%FT%TZ) j$J] $*"; }
declare -A CK=(
  [g3]=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_branch200_gbs16_dec07/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_branch200_gbs16_dec07_j9138552/phase1_step0000400.pt.lean.pt
  [rep]=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_replicate_branch200_gbs16_dec07/dmd10k_phase3_rolling_definitive_4n_no_gan_replicate_branch200_gbs16_dec07_j9130566/phase1_step0000400.pt.lean.pt
  [g3w]=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w4_branch200_gbs16_dec07/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w4_branch200_gbs16_dec07_j9139771/phase1_step0000400.pt.lean.pt )
MODELS=(${PAIR_MODELS:-g3 rep})
for m in "${MODELS[@]}"; do [ -s "${CK[$m]}" ] || { say "missing ${CK[$m]}"; exit 1; }; done
OUT=$A/out/g1
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} contexts=${#CTX[@]}"
for m in "${MODELS[@]}"; do
  TAG=pairs400_$m
  [ -e $OUT/$TAG ] && { say "$OUT/$TAG exists already; refusing to mix outputs"; exit 1; }
  for k in 3 2; do
    pids=()
    for g in 0 1 2 3; do
      sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
      ( CUDA_VISIBLE_DEVICES=$g $PY gen_latents.py --ckpt ${CK[$m]} --tag $TAG --carn-commit auto --seed-chunks $k --last-chunk 14 \
          --seeds 0 1 2 3 --action F --contexts "${sub[@]}" --real-seed-actions --out $OUT 2>&1 \
          | grep --line-buffered -E "^\[gen\] [a-z]|Error|Traceback" | sed -u "s/^/[g$g $m k$k] /" ) &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait $p; done
    say "gen done $m k=$k files=$(ls $OUT/$TAG/*_k$k.pt 2>/dev/null | wc -l)"
  done
  S=$A/out/driftsig_$m; mkdir -p $S
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g $PY drift_signature.py $OUT/$TAG $S "${sub[@]}" --g1 --seeds 0 1 2 3 --no-crops \
        --rows-name rows_g$g.json 2>&1 | grep --line-buffered -E "^\[sig\]|Error|Traceback" | sed -u "s/^/[g$g $m] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  $PY drift_sig_summary.py $S 2>&1 | tee $A/out/driftsig_summary_${m}_j$J.txt
  say "signature done $m"
done
say "ALL DONE"
