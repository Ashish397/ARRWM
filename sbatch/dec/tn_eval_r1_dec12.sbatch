#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-evr1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-12 run 1 (pure rolling, as-designed, j9293584) eval, same protocol as tn_eval_ads_dec11: random-segment commands
# (8 commands, each held 8 chunks = 6 s, seeded per ride, identical for every model), 32 panel rides, 60 s, CARN off;
# action following per chunk; 4-panel videos on the 6 face-checked contexts:
# old control s1200 (G3C5, j9205985) | run 1 s400 | run 1 s800 | run 1 s1000.
# Extra arm last: run 1 s1000 with CARN commit on (G applied at commit, as in training).
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
say() { echo "[TN-EVR1 $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
R1=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n/dmd10k_phase3_pureroll_asdesigned_dec11_4n_j9293584
CTL=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_cont1000_cap34_gbs16_s1200_dec09/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_cont1000_cap34_gbs16_s1200_dec09_j9205985/phase1_step0001200.pt
cd $A/code
for s in 1000 800 400; do
  f=$R1/phase1_step$(printf %07d $s).pt
  [ -s "$f.lean.pt" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$f" 2>&1 | tail -1
  [ -s "$f.lean.pt" ] || { say "no lean ckpt $f.lean.pt"; exit 1; }
done
[ -s "$CTL.lean.pt" ] || { say "no control lean $CTL.lean.pt"; exit 1; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
T10=rs8_r1_s1000; T8=rs8_r1_s800; T4=rs8_r1_s400; TC=rs8_g3c5_s1200; TG=rs8_r1_s1000_carnon
for spec in "$T10:$R1/phase1_step0001000.pt.lean.pt:off" "$TC:$CTL.lean.pt:off" "$T8:$R1/phase1_step0000800.pt.lean.pt:off" \
            "$T4:$R1/phase1_step0000400.pt.lean.pt:off" "$TG:$R1/phase1_step0001000.pt.lean.pt:on"; do
  TAG=${spec%%:*}; rest=${spec#*:}; CK=${rest%:*}; CC=${rest##*:}
  if [ "$(ls $A/out/long/$TAG/*_long.pt 2>/dev/null | wc -l)" -ge 32 ]; then say "$TAG exists"; continue; fi
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "$CK" --tag $TAG --contexts "${sub[@]}" --action RANDSEG \
        --seg-len 8 --seed 0 --last-chunk 82 --carn-commit $CC --out $A/out/long 2>&1 \
        | grep --line-buffered -E "^\[long\]|Error|Traceback" | sed -u "s/^/[$TAG g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  say "$TAG files=$(ls $A/out/long/$TAG/*_long.pt 2>/dev/null | wc -l)"
  $PY analyse_long.py $A/out/long/$TAG 2>&1 | grep -v Warn > $A/out/stats_${TAG}.txt
  if [ "$TAG" = "$TC" ]; then
    $PY paired_long.py $A/out/long/$T10 $A/out/long/$TC > $A/out/paired_${T10}_vs_${TC}.txt 2>&1
    O=$A/out/vid_r1; mkdir -p $O
  fi
done
$PY paired_long.py $A/out/long/$T10 $A/out/long/rs8_paper_s1000 > $A/out/paired_${T10}_vs_rs8_paper_s1000.txt 2>&1
$PY paired_long.py $A/out/long/$T10 $A/out/long/$T4 > $A/out/paired_${T10}_vs_${T4}.txt 2>&1
$PY paired_long.py $A/out/long/$TG $A/out/long/$T10 > $A/out/paired_${TG}_vs_${T10}.txt 2>&1
O=$A/out/vid_r1; mkdir -p $O
g=0; for c in frodobots-a20 frodobots-m89 spatialvid-sample13 ego4d-de54e5c6 sekai-krakow frodobots-u04; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --out $O/r1_$c.mp4 \
      --pt $A/out/long/$TC/${c}_RANDSEG_s0_long.pt $A/out/long/$T4/${c}_RANDSEG_s0_long.pt $A/out/long/$T8/${c}_RANDSEG_s0_long.pt $A/out/long/$T10/${c}_RANDSEG_s0_long.pt \
      --labels "Old control step 1200" "Run 1 step 400" "Run 1 step 800" "Run 1 step 1000" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait
say "VIDEOS DONE"
mkdir -p $A/out/af_r1; cd $A/rec
for T in $T10 $TC $T8 $T4 $TG; do
  for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY action_follow.py $A/out/af_r1/af_${T}_g$g.csv $g 4 $T 2>&1 | grep -v Warn & done; wait
done
say "ALL DONE"
