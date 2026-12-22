#!/bin/bash
# Dec-08 action clips (user: "Do you have any clips with turning or backwards? I want to see if gan4x does better"): 30 s
# rollouts (gen_long.py, chunks to 40) with command R (turn right), L (turn left), B (backwards) for REP (no GAN), G3 (GAN 1x)
# and G3W (GAN 4x), rolling step 400, seed 0, same frame-locked noise across models, CARN off; 2 face-checked contexts.
# Then one 3-panel video per (context, action). Analysis only, 1 node.
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-actvid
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
E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm; PY=$E/bin/python3.10
LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json
export ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache OMP_NUM_THREADS=16
cd $A/code; J=$SLURM_JOB_ID
say() { echo "[TN-ACTVID $(date -u +%FT%TZ) j$J] $*"; }
declare -A CK=(
  [rep]=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_replicate_branch200_gbs16_dec07/dmd10k_phase3_rolling_definitive_4n_no_gan_replicate_branch200_gbs16_dec07_j9130566/phase1_step0000400.pt.lean.pt
  [g3]=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_branch200_gbs16_dec07/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_branch200_gbs16_dec07_j9138552/phase1_step0000400.pt.lean.pt
  [g3w]=$LG/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w4_branch200_gbs16_dec07/dmd10k_phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w4_branch200_gbs16_dec07_j9139771/phase1_step0000400.pt.lean.pt )
for m in rep g3 g3w; do [ -s "${CK[$m]}" ] || { say "missing ${CK[$m]}"; exit 1; }; done
CTX="frodobots-a20 frodobots-m89"; OUT=$A/out/long
say "start node=${SLURM_JOB_NODELIST:-?}"
# 9 (model, action) jobs over 4 GPUs, each covering both contexts
jobs=(); for m in rep g3 g3w; do for act in R L B; do jobs+=("$m:$act"); done; done
run_one() { local g=$1 m=${2%%:*} act=${2##*:}; local tag=act30_${m}_$act
  [ -e $OUT/$tag ] && { say "$tag exists; skipping"; return; }
  CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt ${CK[$m]} --tag $tag --contexts $CTX --action $act --seed 0 \
    --last-chunk 40 --carn-commit off --out $OUT 2>&1 | grep --line-buffered -E "^\[long\] done|Error|Traceback" | sed -u "s/^/[g$g $tag] /"; }
for g in 0 1 2 3; do
  ( sleep $((g * 20)); for i in "${!jobs[@]}"; do [ $((i % 4)) -eq $g ] && run_one $g "${jobs[$i]}"; done ) &
done
wait
say "gen done: $(ls $OUT/act30_*/*_long.pt 2>/dev/null | wc -l) rollouts"
V=$A/out/vid_act30_j$J; mkdir -p $V; pids=(); g=0
for c in $CTX; do for act in R L B; do
  ( gg=$((g % 4)); sleep $((gg * 15)); CUDA_VISIBLE_DEVICES=$gg $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 27 --out $V/act_${act}_$c.mp4 \
      --pt $OUT/act30_rep_$act/${c}_${act}_s0_long.pt $OUT/act30_g3_$act/${c}_${act}_s0_long.pt $OUT/act30_g3w_$act/${c}_${act}_s0_long.pt \
      --labels "No GAN (REP) - $act" "GAN 1x (G3) - $act" "GAN 4x (G3W) - $act" 2>&1 | grep -E "^\[vid\]|Error|Traceback" ) &
  pids+=($!); g=$((g + 1)); [ $((g % 4)) -eq 0 ] && { for p in "${pids[@]}"; do wait $p; done; pids=(); }
done; done
for p in "${pids[@]}"; do wait $p; done
ls -la $V; say "ALL DONE"
