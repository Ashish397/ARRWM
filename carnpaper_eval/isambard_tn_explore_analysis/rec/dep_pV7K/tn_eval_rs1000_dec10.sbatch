#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-eval-rs1000
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --no-requeue
# Dec-10 RANDOM-SEGMENT eval (user: test breakdown + action following without driving into new places): every ride gets
# a seeded random sequence of the 8 movement commands, each held 4 chunks (3 s), consecutive commands different; the
# same sequence for every model on a ride. 32 panel rides, 60 s, CARN off. Models: A5.1G4 s800, A4.1 s800, paper s1000.
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
say() { echo "[TN-RS $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
SD=$LG/dmd10k_phase3_rolling_definitive_4n_ganx4_ms3_carnA51_chunkF02_seedlast_guard_branch200_gbs16_s1000_dec09/dmd10k_phase3_rolling_definitive_4n_ganx4_ms3_carnA51_chunkF02_seedlast_guard_branch200_gbs16_s1000_dec09_j9217066/phase1_step0001000.pt.lean.pt
SA=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA41_Fall_guard_cont400_gbs16_s1000_dec09/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA41_Fall_guard_cont400_gbs16_s1000_dec09_j9196689/phase1_step0000800.pt.lean.pt
SP=$A/ckpt/paper_s1000.lean.pt
[ -s "$SD" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "${SD%.lean.pt}" 2>&1 | tail -1
for spec in "rs8_1000_cg1a51g4|$SD" "rs8_800_cg1a51g4|$LG/dmd10k_phase3_rolling_definitive_4n_ganx4_ms3_carnA51_chunkF02_seedlast_guard_branch200_gbs16_s1000_dec09/dmd10k_phase3_rolling_definitive_4n_ganx4_ms3_carnA51_chunkF02_seedlast_guard_branch200_gbs16_s1000_dec09_j9217066/phase1_step0000800.pt.lean.pt" "rs8_paper_s1000|$SP"; do
  TAG=${spec%%|*}; CK=${spec##*|}; [ -s "$CK" ] || { say "missing $CK"; continue; }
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
for p in "rs8_1000_cg1a51g4 rs8_800_cg1a51g4" "rs8_1000_cg1a51g4 rs8_paper_s1000"; do set -- $p; $PY paired_long.py $A/out/long/$1 $A/out/long/$2 > $A/out/paired_${1}_vs_${2}.txt 2>&1; done
O=$A/out/vid_rs8_1000; mkdir -p $O
g=0; for c in frodobots-a20 frodobots-m89 spatialvid-sample13 ego4d-de54e5c6 sekai-krakow frodobots-u04; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --out $O/rs8_1000_$c.mp4 \
      --pt $A/out/long/rs8_800_cg1a51g4/${c}_RANDSEG_s0_long.pt $A/out/long/rs8_paper_s1000/${c}_RANDSEG_s0_long.pt $A/out/long/rs8_1000_cg1a51g4/${c}_RANDSEG_s0_long.pt \
      --labels "A5.1G4 step 800" "Paper model (no GAN) step 1000" "A5.1G4 step 1000" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait; ls -la $O
say "ALL DONE"
# then action following on the new rollouts (+ the step-800 ones for the paired comparison)
mkdir -p $A/out/af8; cd $A/rec
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY action_follow.py $A/out/af8/af_g$g.csv $g 4 rs8_1000_cg1a51g4 rs8_800_cg1a51g4 rs8_paper_s1000 2>&1 | grep -v Warn & done; wait
echo "[RS1000] ALL DONE"
