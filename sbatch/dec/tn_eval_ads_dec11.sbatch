#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-evads
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-11 as-designed STATIONARY step-200 check (same protocol as tn_eval_a6_dec10): random-segment commands (8 commands,
# each held 8 chunks = 6 s, seeded per ride, identical for every model), 32 panel rides, 60 s, CARN off; action following
# per chunk; 3-panel videos on the 6 face-checked contexts: paper model s1000 | August stationary s200 (old recipe,
# no GAN) | new as-designed stationary s200 (GAN w0.3 g3 + CARN + frozen critic + causal teacher).
# Env: NEWJ (stationary job id), STEP (default 200).
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
say() { echo "[TN-ADSEV $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
STEP=${STEP:-200}; NEWJ=${NEWJ:?set NEWJ}
DN=phase3_stationary_definitive_8n_asdesigned_gbs32_dec10
DO=phase3_stationary_definitive_8n_no_gan_gbs32_2808
NEWF=$LG/dmd10k_$DN/dmd10k_${DN}_j$NEWJ/phase1_step$(printf %07d $STEP).pt
OLDF=$(ls $LG/dmd10k_$DO/*/phase1_step$(printf %07d $STEP).pt | head -1)
cd $A/code
for f in "$NEWF" "$OLDF"; do
  [ -s "$f.lean.pt" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$f" 2>&1 | tail -1
  [ -s "$f.lean.pt" ] || { say "no lean ckpt $f.lean.pt"; exit 1; }
done
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
TN=rs8_ads_s$STEP; TO=rs8_aug_stat_s$STEP
for spec in "$TN:$NEWF.lean.pt" "$TO:$OLDF.lean.pt"; do
  TAG=${spec%%:*}; CK=${spec#*:}
  if [ "$(ls $A/out/long/$TAG/*_long.pt 2>/dev/null | wc -l)" -ge 32 ]; then say "$TAG exists"; continue; fi
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "$CK" --tag $TAG --contexts "${sub[@]}" --action RANDSEG \
        --seg-len 8 --seed 0 --last-chunk 82 --carn-commit off --out $A/out/long 2>&1 \
        | grep --line-buffered -E "^\[long\]|Error|Traceback" | sed -u "s/^/[$TAG g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  say "$TAG files=$(ls $A/out/long/$TAG/*_long.pt 2>/dev/null | wc -l)"
  $PY analyse_long.py $A/out/long/$TAG 2>&1 | grep -v Warn > $A/out/stats_${TAG}.txt
done
$PY paired_long.py $A/out/long/$TN $A/out/long/$TO > $A/out/paired_${TN}_vs_${TO}.txt 2>&1
$PY paired_long.py $A/out/long/$TN $A/out/long/rs8_paper_s1000 > $A/out/paired_${TN}_vs_rs8_paper_s1000.txt 2>&1
O=$A/out/vid_$TN; mkdir -p $O
g=0; for c in frodobots-a20 frodobots-m89 spatialvid-sample13 ego4d-de54e5c6 sekai-krakow frodobots-u04; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --out $O/${TN}_$c.mp4 \
      --pt $A/out/long/rs8_paper_s1000/${c}_RANDSEG_s0_long.pt $A/out/long/$TO/${c}_RANDSEG_s0_long.pt $A/out/long/$TN/${c}_RANDSEG_s0_long.pt \
      --labels "Paper model step 1000" "August stationary step $STEP (old recipe, no GAN)" "As-designed stationary step $STEP" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait
mkdir -p $A/out/af_ads; cd $A/rec
for T in $TN $TO; do
  for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY action_follow.py $A/out/af_ads/af_${T}_g$g.csv $g 4 $T 2>&1 | grep -v Warn & done; wait
done
say "ALL DONE"
