#!/bin/bash
# Dec-08 where do the 3-chunk-entry and 1-chunk-entry videos separate? (analysis only, 1 node)
# G3W (GAN 4x, rolling step 400): gen_latents.py k3 (3 real seed chunks) and k1 (1 real seed chunk; chunks 1-2 generated with
# the ride's recorded actions), SAME frame-locked noise, 32 panel contexts x seeds 0 1, command F, chunks to 40 (~30 s).
# Then pair_gap_curve.py --other k1 (relative latent difference per chunk + per-ride separation chunk) and side-by-side
# k3 | k1 videos with chunk numbers for 3 face-free contexts.
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-sep31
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
E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm; PY=$E/bin/python3.10
LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache OMP_NUM_THREADS=16
export CARN_FN_PATH=$A/code/carnv3/forward_noiser.py
cd $A/code; J=$SLURM_JOB_ID
say() { echo "[TN-SEP31 $(date -u +%FT%TZ) j$J] $*"; }
CK=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w4_branch200_gbs16_dec07/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w4_branch200_gbs16_dec07_j9139771/phase1_step0000400.pt.lean.pt
[ -s $CK ] || { say "missing $CK"; exit 1; }
OUT=$A/out/g1; TAG=sep31_g3w
[ -e $OUT/$TAG ] && { say "$OUT/$TAG exists; refusing to mix"; exit 1; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "start node=${SLURM_JOB_NODELIST:-?} contexts=${#CTX[@]}"
for k in 3 1; do
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( sleep $((g * 20)); CUDA_VISIBLE_DEVICES=$g $PY gen_latents.py --ckpt $CK --tag $TAG --carn-commit off --seed-chunks $k --last-chunk 40 \
        --seeds 0 1 --action F --contexts "${sub[@]}" --real-seed-actions --out $OUT 2>&1 \
        | grep --line-buffered -E "Error|Traceback" | sed -u "s/^/[g$g k$k] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  say "gen done k=$k files=$(ls $OUT/$TAG/*_k$k.pt 2>/dev/null | wc -l)"
done
$PY pair_gap_curve.py $OUT/$TAG --other k1 --thresholds 0.3 0.4 0.5 0.6 0.7 2>&1 | grep -v Warn | tee $A/out/gapcurve_3v1_g3w_j$J.txt
V=$A/out/vid_sep31_j$J; mkdir -p $V; pids=(); g=0
for c in frodobots-a20 frodobots-m89 spatialvid-sample13; do
  ( sleep $((g * 20)); CUDA_VISIBLE_DEVICES=$g $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 26 --no-seed-label --out $V/sep31_$c.mp4 \
      --pt $OUT/$TAG/${c}_F_s0_k3.pt $OUT/$TAG/${c}_F_s0_k1.pt --labels "3 real chunks in" "1 real chunk in" 2>&1 \
      | grep -E "^\[vid\]|Error|Traceback" ) &
  pids+=($!); g=$((g + 1))
done
for p in "${pids[@]}"; do wait $p; done
ls -la $V; say "ALL DONE"
