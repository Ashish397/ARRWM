#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-tst-s0
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 conddisc TESTER Stage 0 (offline, no training, no new rollouts): 0a = is run 1d's unconditional pixel-GAN D
# pulling toward built-up scenes (and run 1's toward parks)? 0b = do the scene-faithfulness metrics separate real futures
# from existing rollouts, and do they move between run-1d checkpoints 200 steps apart (power for Stage 2)?
# Inputs: existing out/long/<tag> RANDSEG rollouts, run-1d full checkpoints (read-only, mmap), run 1 D (judge_r4).
#   sbatch tn_tst_s0_dec14.sbatch
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TST-S0 $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
mkdir -p $O/s0/faith
SRC="real es_init es_r1_s400 es_r1_s600 es_r1_s800 es_r1_s1000 es_r1d_s400 es_r1d_s600 es_r1d_s800 es_r1d_s1000"
for t in $SRC; do [ "$t" = real ] || [ "$(ls $A/out/long/$t/fb-*_RANDSEG_s0_long.pt 2>/dev/null | wc -l)" -ge 19 ] || say "WARNING: $t incomplete"; done
# 0a prep (GPU 0: extract D states from the 46 GB checkpoints via mmap + decode real/fake frames) || 0b extract (GPUs 1-3)
( CUDA_VISIBLE_DEVICES=0 $NUMA $PY $T/s0_hyp_d.py prep $O/s0 --steps 400 600 1000 2>&1 | grep -v -i warn | sed -u "s/^/[0a] /" ) &
for g in 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g $NUMA $PY $T/s0_faith.py extract $O/s0/faith --sources $SRC --shard $((g - 1)) --nshard 3 2>&1 \
      | grep -E "^\[faith\]|Error|Traceback" | sed -u "s/^/[0b g$g] /" ) &
done
wait
say "extract done: $(ls $O/s0/faith/emb | wc -l) embedding files (expect 170)"
i=0
for d in r1_s800 r1d_s400 r1d_s600 r1d_s1000; do
  ( CUDA_VISIBLE_DEVICES=$i $NUMA $PY $T/s0_hyp_d.py score $O/s0 --d $d 2>&1 | grep -E "^\[hyp\]|Error|Traceback" ) &
  i=$((i + 1))
done
wait
CUDA_VISIBLE_DEVICES=0 $PY $T/s0_hyp_d.py summary $O/s0 2>&1 | grep -v -i warn | tee $O/s0/hyp_report.txt
CUDA_VISIBLE_DEVICES=0 $PY $T/s0_faith.py summary $O/s0/faith --sources $SRC \
  --compare es_r1d_s400:real es_r1d_s600:real es_r1d_s800:real es_r1d_s1000:real es_init:real \
            es_r1d_s400:es_r1d_s600 es_r1d_s600:es_r1d_s800 es_r1d_s800:es_r1d_s1000 es_r1d_s400:es_r1d_s1000 \
            es_init:es_r1d_s600 es_r1_s600:es_r1d_s600 es_r1_s400:es_r1_s600 es_r1_s600:es_r1_s800 \
  2>&1 | grep -v -i warn | tee $O/s0/faith_report.txt
say "ALL DONE (reports: $O/s0/hyp_report.txt $O/s0/faith_report.txt; ascent sheet needs FACE REVIEW before showing)"
