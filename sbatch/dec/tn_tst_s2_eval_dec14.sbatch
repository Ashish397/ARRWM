#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-tst-s2ev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 conddisc TESTER Stage 2 eval: arms A (uncond) / B (cond) at S0+100 and S0+200, eval protocol of every run so far
# (28 held-out contexts [+ reviewed extras], RANDSEG seed 0, 60 s, CARN off), then: faithfulness metrics (s0_faith, same
# rides/centring as Stage 0), judge, action following, TN stats, and comparison VIDEOS with burned-in commands
# (multi_video.py --randseg-seed 0, decode_video with true context; VC contexts are the face-reviewed eval contexts).
#   sbatch --export=ALL,S0=400,JA=<armA job>,JB=<armB job> tn_tst_s2_eval_dec14.sbatch
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TST-S2EV $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
S0=${S0:?}; S1s=$((S0 + 100)); S2s=$((S0 + 200))
IDX=$A/bundles/evalset_dec12_index.json; [ -s $O/s0c/index_merged.json ] && IDX=$O/s0c/index_merged.json
export ARRWM_BUNDLES=$IDX
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$IDX'))['rows']))"))
runck() { printf "%s/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R1eAB%s_s%s/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R1eAB%s_s%s_j%s/phase1_step%07d.pt" "$LG" "$1" "$S0" "$1" "$S0" "$2" "$3"; }
declare -A CK=([es_r1eA_s$S1s]=$(runck A $JA $S1s) [es_r1eA_s$S2s]=$(runck A $JA $S2s) [es_r1eB_s$S1s]=$(runck B $JB $S1s) [es_r1eB_s$S2s]=$(runck B $JB $S2s))
TAGS="es_r1eB_s$S2s es_r1eA_s$S2s es_r1eB_s$S1s es_r1eA_s$S1s"           # final step first (videos need it)
cd $A/code
for TG in $TAGS; do
  C=${CK[$TG]}; [ -s "$C" ] || { say "missing $C"; continue; }
  [ -s "$C.lean.pt" ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" "$C" 2>&1 | tail -1
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "$C.lean.pt" --tag $TG --contexts "${sub[@]}" --action RANDSEG \
        --seg-len 8 --seed 0 --last-chunk 82 --carn-commit off --out $A/out/long 2>&1 | grep --line-buffered -E "Error|Traceback" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  say "$TG: $(ls $A/out/long/$TG/*_long.pt 2>/dev/null | wc -l) rollouts"
done
# videos: KL init | run 1d (4-node) at S0+200 | arm A | arm B at S0+200 (same contexts, same noise, commands burned in)
V=$O/s2_vid_s$S2s; mkdir -p $V
g=0; for c in "${VC[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --randseg-seed 0 --out $V/r1e_ab_s${S2s}_$c.mp4 \
      --pt $A/out/long/es_init/${c}_RANDSEG_s0_long.pt $A/out/long/es_r1d_s$S2s/${c}_RANDSEG_s0_long.pt \
           $A/out/long/es_r1eA_s$S2s/${c}_RANDSEG_s0_long.pt $A/out/long/es_r1eB_s$S2s/${c}_RANDSEG_s0_long.pt \
      --labels "KL ODE start" "Run 1d step $S2s (4 nodes)" "Arm A uncond step $S2s (1 node)" "Arm B cond D step $S2s (1 node)" 2>&1 | grep -E 'Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait
say "VIDEOS DONE ($V)"
# faithfulness metrics: same embeddings dir as Stage 0 (real + baselines reused; only the 4 new tags are extracted)
SRC="real es_init es_r1d_s$S0 es_r1d_s$S2s es_r1eA_s$S1s es_r1eB_s$S1s es_r1eA_s$S2s es_r1eB_s$S2s"
FD=$O/s0/faith; [ "$IDX" != "$A/bundles/evalset_dec12_index.json" ] && FD=$O/s0x/faith
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g $NUMA $PY $T/s0_faith.py extract $FD --index $IDX --long-root $A/out/long $O/long_x --sources $SRC \
      --shard $g --nshard 4 2>&1 | grep -E "Error|Traceback|MISSING" ) &
done; wait
CUDA_VISIBLE_DEVICES=0 $PY $T/s0_faith.py summary $FD --index $IDX --sources $SRC --primary-block ${PB:-2} \
  --compare es_r1eA_s$S2s:es_r1eB_s$S2s es_r1eA_s$S1s:es_r1eB_s$S1s es_r1d_s$S0:es_r1eA_s$S2s es_r1d_s$S0:es_r1d_s$S2s \
            es_r1eB_s$S2s:real es_r1eA_s$S2s:real 2>&1 | grep -v -i warn | tee $O/s2_faith_report_s$S2s.txt
cp $FD/summary.json $O/s2_faith_summary_s$S2s.json
# TN stats, judge, action following (existing tools, like-for-like with every earlier eval)
for P in "es_r1eA_s$S2s es_r1eB_s$S2s" "es_r1eA_s$S1s es_r1eB_s$S1s"; do set -- $P; $PY paired_long.py $A/out/long/$1 $A/out/long/$2 > $O/s2_paired_$2_vs_$1.txt 2>&1; done
CUDA_VISIBLE_DEVICES=0 $PY judge_frames.py score $A/out/judge_r4 es_r1eA_s$S2s es_r1eB_s$S2s 2>&1 | grep -E "judge|Error|Traceback"
$PY judge_summary.py $A/out/judge_r4 es_init es_r1d_s$S2s es_r1eA_s$S2s es_r1eB_s$S2s real 2>&1 | grep -v -i warn | tee $O/s2_judge_s$S2s.txt
mkdir -p $A/out/af_es; cd $A/rec
for TG in es_r1eA_s$S2s es_r1eB_s$S2s; do
  [ -s $A/out/af_es/af_${TG}_g0.csv ] || { for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY action_follow.py $A/out/af_es/af_${TG}_g$g.csv $g 4 $TG 2>&1 | grep -v Warn & done; wait; }
done
$PY $A/rec/af_es_sum.py es_r1eB_s$S2s es_r1eA_s$S2s 2>&1 | grep -v -i warn | tee $O/s2_af_s$S2s.txt
$PY $T/s2_report.py $O --s0 $S0 --pb ${PB:-2} 2>&1 | tee $O/s2_verdict_s$S2s.txt
say "ALL DONE"
