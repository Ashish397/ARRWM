#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-eval-a6
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
# Dec-10 A6 checkpoint check (user: check every 200 steps). Random-segment eval (8 commands, each held 8 chunks = 6 s,
# seeded per ride, same sequence for every model), 32 panel rides, 60 s, CARN off; action following; 6 videos vs the
# existing A5.1G4 s800 and paper s1000 rollouts (same seeds). Env: STEP (e.g. 400); optional ARM (A6|A6B), HJ (holder job).
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
say() { echo "[TN-A6EV $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
ARM=${ARM:-A6}; HJ=${HJ:-9217066}; LT=$(echo $ARM | tr A-Z a-z)
if [ $ARM = A6B ]; then D=phase3_rolling_definitive_4n_gan01_ms3_carnA51_onlinecritic_g25_actgan_branch200_gbs16_dec10; else D=phase3_rolling_definitive_4n_gan01_ms3_carnA51_onlinecritic_actgan_branch200_gbs16_dec10; fi
CKF=$LG/dmd10k_$D/dmd10k_${D}_j$HJ/phase1_step$(printf %07d $STEP).pt; CK=$CKF.lean.pt; TAG=rs8_${LT}_s$STEP
cd $A/code
[ -s "$CK" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$CKF" 2>&1 | tail -1
[ -s "$CK" ] || { say "no lean ckpt $CK"; exit 1; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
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
$PY paired_long.py $A/out/long/$TAG $A/out/long/rs8_800_cg1a51g4 > $A/out/paired_${TAG}_vs_rs8_800_cg1a51g4.txt 2>&1
$PY paired_long.py $A/out/long/$TAG $A/out/long/rs8_paper_s1000 > $A/out/paired_${TAG}_vs_rs8_paper_s1000.txt 2>&1
O=$A/out/vid_$TAG; mkdir -p $O
g=0; for c in frodobots-a20 frodobots-m89 spatialvid-sample13 ego4d-de54e5c6 sekai-krakow frodobots-u04; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --out $O/${TAG}_$c.mp4 \
      --pt $A/out/long/rs8_800_cg1a51g4/${c}_RANDSEG_s0_long.pt $A/out/long/rs8_paper_s1000/${c}_RANDSEG_s0_long.pt $A/out/long/$TAG/${c}_RANDSEG_s0_long.pt \
      --labels "A5.1G4 step 800" "Paper model (no GAN) step 1000" "$ARM step $STEP" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait
mkdir -p $A/out/af_a6; cd $A/rec
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY action_follow.py $A/out/af_a6/af_${LT}_s${STEP}_g$g.csv $g 4 $TAG 2>&1 | grep -v Warn & done; wait
say "ALL DONE"
