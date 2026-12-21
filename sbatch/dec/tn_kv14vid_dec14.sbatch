#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-kv14
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 (user: "Just generate with a higher context to see if it goes away"). The 14-chunk-memory rollouts already exist
# (cancelled j9399414 finished all rollouts): videos KL start 7 | KL start 14 | run 1d s800 7 | run 1d s800 14 chunks of
# memory, and own-ride identity per 15 s block for the two 14-chunk sources (same Stage-0 metric, existing embeddings reused).
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TN-KV14 $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
NEW="mem_init_kv14 mem_r1d800_kv14"
V=$O/vid_kv14; mkdir -p $V
g=0; for c in fb-green-20240319135623 fb-plaza-20240304015256 fb-campus-20240315080830 fb-residential-20240328053605 fb-urban_other-20240502010603; do
  ( CUDA_VISIBLE_DEVICES=$g $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --randseg-seed 0 --out $V/kv14_$c.mp4 \
      --pt $A/out/long/es_init/${c}_RANDSEG_s0_long.pt $A/out/long/mem_init_kv14/${c}_RANDSEG_s0_long.pt \
           $A/out/long/es_r1d_s800/${c}_RANDSEG_s0_long.pt $A/out/long/mem_r1d800_kv14/${c}_RANDSEG_s0_long.pt \
      --labels "KL start, 7-chunk memory" "KL start, 14-chunk memory" "Run 1d s800, 7-chunk memory" "Run 1d s800, 14-chunk memory" \
      2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$(( (g + 1) % 4 )); [ $g -eq 0 ] && wait
done
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g $NUMA $PY $T/s0_faith.py extract $O/s0/faith --sources $NEW --shard $g --nshard 4 2>&1 | grep -E "Error|Traceback" ) &
done; wait
say "VIDEOS+EXTRACT DONE"
$PY $T/s0_faith.py summary $O/s0/faith --sources es_init es_r1d_s800 $NEW --compare es_init:mem_init_kv14 es_r1d_s800:mem_r1d800_kv14 \
  2>&1 | grep -v -i warn > $O/kv14_report.txt
say "ALL DONE ($O/kv14_report.txt $V)"
