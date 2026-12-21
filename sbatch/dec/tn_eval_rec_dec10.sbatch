#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-eval-rec
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
# Dec-10 RECORDED-MOTION eval (user: "use recorded motion in the evaluation rides"): 12 panel rides with >= 60 s of real
# footage (5 FrodoBots: training-data motion; 7 Ego4D: CoTracker3 -> pca_raw, same recipe as the seed actions), each
# generated chunk conditioned on the ride's own recorded command instead of constant forward. Models: A5.1G4 s800,
# A4.1 s800, paper s1000. CARN off. Then stats, paired comparisons and 60 s videos (6 rides).
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; R=$A/rec; LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache
export TORCH_HOME=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring/torch_home PATH=$E/bin:$PATH TMPDIR=/tmp
say() { echo "[TN-REC $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $R
[ -s rec_actions_ego4d.json ] || CUDA_VISIBLE_DEVICES=0 $PY ego4d_rec_isb.py ego4d_list.json ego4d_src rec_actions_ego4d.json 2>&1 | grep -v Warn
$PY - <<'PYX'
import json
f = json.load(open('rec_actions_frodo.json')); e = json.load(open('rec_actions_ego4d.json'))
keep_f = ['frodobots-u04', 'frodobots-a20', 'frodobots-m30', 'frodobots-m89', 'frodobots-m128']
acts = {c: f['actions'][c] for c in keep_f}
acts.update({c: v for c, v in e['actions'].items() if len(v) >= 80})
json.dump({'actions': acts}, open('rec_actions_all.json', 'w')); print('rec rides', len(acts), sorted(acts))
PYX
CTX=($($PY -c "import json;print(' '.join(sorted(json.load(open('$R/rec_actions_all.json'))['actions'])))"))
say "contexts ${#CTX[@]}: ${CTX[*]}"
cd $A/code
SD=$LG/dmd10k_phase3_rolling_definitive_4n_ganx4_ms3_carnA51_chunkF02_seedlast_guard_branch200_gbs16_s1000_dec09/dmd10k_phase3_rolling_definitive_4n_ganx4_ms3_carnA51_chunkF02_seedlast_guard_branch200_gbs16_s1000_dec09_j9217066/phase1_step0000800.pt.lean.pt
SA=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA41_Fall_guard_cont400_gbs16_s1000_dec09/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA41_Fall_guard_cont400_gbs16_s1000_dec09_j9196689/phase1_step0000800.pt.lean.pt
SP=$A/ckpt/paper_s1000.lean.pt
for spec in "rec800_cg1a51g4|$SD" "rec800_cg1a41c4|$SA" "rec_paper_s1000|$SP"; do
  TAG=${spec%%|*}; CK=${spec##*|}; [ -s "$CK" ] || { say "missing $CK"; continue; }
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "$CK" --tag $TAG --contexts "${sub[@]}" --action REC \
        --action-file $R/rec_actions_all.json --seed 0 --last-chunk 82 --carn-commit off --out $A/out/long 2>&1 \
        | grep --line-buffered -E "^\[long\]|Error|Traceback" | sed -u "s/^/[$TAG g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  say "$TAG files=$(ls $A/out/long/$TAG/*_long.pt 2>/dev/null | wc -l)"
  $PY analyse_long.py $A/out/long/$TAG 2>&1 | grep -v Warn > $A/out/stats_${TAG}.txt
done
for p in "rec800_cg1a51g4 rec800_cg1a41c4" "rec800_cg1a51g4 rec_paper_s1000"; do set -- $p; $PY paired_long.py $A/out/long/$1 $A/out/long/$2 > $A/out/paired_${1}_vs_${2}.txt 2>&1; done
O=$A/out/vid_rec800; mkdir -p $O
g=0; for c in frodobots-a20 frodobots-m89 frodobots-m128 ego4d-de54e5c6 ego4d-8ed9e028 ego4d-3abe265d; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --out $O/rec800_$c.mp4 \
      --pt $A/out/long/rec800_cg1a41c4/${c}_REC_s0_long.pt $A/out/long/rec_paper_s1000/${c}_REC_s0_long.pt $A/out/long/rec800_cg1a51g4/${c}_REC_s0_long.pt \
      --labels "A4.1 (GAN 1x + CARN) step 800" "Paper model (no GAN) step 1000" "A5.1G4 (GAN 4x + CARN) step 800" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait; ls -la $O
say "ALL DONE"
