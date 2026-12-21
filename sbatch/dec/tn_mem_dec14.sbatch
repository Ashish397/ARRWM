#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-mem
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 MEMORY INVESTIGATION (user: "Investigate what messes it up"). Inference only, existing checkpoints.
# Stage 0 found ride identity (own-context margin) gone by 15-30 s in EVERY model incl. the KL start. The engine attends
# over a 21-frame (7-chunk) sliding window with NO pinned frames (trained sink_size=0), so the 9-latent seed is out of
# attention ~5 s after the seed. Tests: (1) fine 0-20 s identity curve (does it drop when the seed leaves the window?);
# (2) same rollouts with the first seed chunk pinned (sink 3 frames, out of the trained regime) and with a 14-chunk span.
# Same 17 rides with a full 60 s real future, RANDSEG seed 0 commands, CARN off, as the existing es_* rollouts.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TN-MEM $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
CTX=($($PY -c "import sys; sys.path.insert(0,'$T'); import common as C; print(' '.join(r['context_id'] for r in C.eval_rows(with_future=True)))"))
say "rides: ${#CTX[@]}"
R1D800=$(r1d_ckpt 800).lean.pt; INIT=$A/ckpt/ode400_init.lean.pt
[ -s $R1D800 ] && [ -s $INIT ] || { say "missing ckpt"; exit 1; }
gen() {  # gpu tag ckpt args...
  local g=$1 tag=$2 ck=$3; shift 3
  CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_mem.py --ckpt $ck --tag $tag --contexts "${CTX[@]}" --action RANDSEG \
    --seg-len 8 --seed 0 --last-chunk 82 --carn-commit off --out $A/out/long "$@" 2>&1 \
    | grep --line-buffered -E "^\[long\]|Error|Traceback|sink_size" | sed -u "s/^/[$tag] /"
}
gen 0 mem_r1d800_sink3 $R1D800 --sink 3 &
gen 1 mem_r1d800_kv14 $R1D800 --kv-chunks 14 &
gen 2 mem_init_sink3 $INIT --sink 3 &
gen 3 mem_init_kv14 $INIT --kv-chunks 14 &
wait
NEW="mem_r1d800_sink3 mem_r1d800_kv14 mem_init_sink3 mem_init_kv14"
for t in $NEW; do say "$t files=$(ls $A/out/long/$t/*_long.pt 2>/dev/null | wc -l)"; done
# (1) coarse 15 s blocks, same OUT as Stage 0 (reuses real / es_* embeddings and mu_ref)
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g $NUMA $PY $T/s0_faith.py extract $O/s0/faith --sources $NEW --shard $g --nshard 4 2>&1 | grep -E "Error|Traceback" ) &
done; wait
# (2) fine 2.5 s blocks over 0-20 s (own OUT dir, own mu_ref)
FS="real es_init es_r1_s800 es_r1d_s800 $NEW"
export FAITH_BLOCKS="0:2.5,2.5:5,5:7.5,7.5:10,10:12.5,12.5:15,15:17.5,17.5:20" FAITH_NK=8
mkdir -p $O/mem_fine
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g $NUMA $PY $T/s0_faith.py extract $O/mem_fine --sources $FS --shard $g --nshard 4 2>&1 | grep -E "Error|Traceback" ) &
done; wait
$PY $T/s0_faith.py summary $O/mem_fine --sources $FS --compare es_r1d_s800:mem_r1d800_sink3 es_r1d_s800:mem_r1d800_kv14 es_init:mem_init_sink3 es_init:mem_init_kv14 \
  2>&1 | grep -v -i warn > $O/mem_fine_report.txt
unset FAITH_BLOCKS FAITH_NK
$PY $T/s0_faith.py summary $O/s0/faith --sources es_init es_r1d_s800 $NEW \
  --compare es_r1d_s800:mem_r1d800_sink3 es_r1d_s800:mem_r1d800_kv14 es_init:mem_init_sink3 es_init:mem_init_kv14 \
  2>&1 | grep -v -i warn > $O/mem_coarse_report.txt
# videos: run 1d s800 trained memory | first seed chunk pinned | span 14 (FrodoBots eval rides with a real future)
V=$O/vid_mem; mkdir -p $V
g=0; for c in fb-green-20240319135623 fb-plaza-20240304015256 fb-campus-20240315080830 fb-residential-20240328053605 fb-urban_other-20240502010603; do
  ( CUDA_VISIBLE_DEVICES=$g $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --randseg-seed 0 --out $V/mem_r1d800_$c.mp4 \
      --pt $A/out/long/es_r1d_s800/${c}_RANDSEG_s0_long.pt $A/out/long/mem_r1d800_sink3/${c}_RANDSEG_s0_long.pt $A/out/long/mem_r1d800_kv14/${c}_RANDSEG_s0_long.pt \
      --labels "Run 1d s800 (7-chunk memory)" "First seed chunk pinned" "14-chunk memory" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$(( (g + 1) % 4 )); [ $g -eq 0 ] && wait
done; wait
say "ALL DONE ($O/mem_fine_report.txt $O/mem_coarse_report.txt $V)"
