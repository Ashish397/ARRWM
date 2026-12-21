#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-tst-s0c
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 conddisc TESTER Stage 0c (OPTIONAL; only if Stage 0 says n=3 green rides cannot measure the green->built failure).
#   MODE=sheets   : pick extra held-out windows (12 green, 6 built, 4 residential), write bundles + FACE-REVIEW sheets. ~15 min.
#   (then: review $O/s0c/sheets/*.jpg; python s1_select.py finalize $O/s0c --reject id1,id2  -> index_merged.json)
#   MODE=rollouts : baseline 60 s RANDSEG rollouts on the reviewed extra windows for es_init + es_r1d_s{400,600,800}
#                   (existing checkpoints, eval protocol, out: $O/long_x/<tag>) + their faithfulness embeddings. ~60 min.
#   sbatch --export=ALL,MODE=sheets tn_tst_s0c_dec14.sbatch
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TST-S0C $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
X=$O/s0c; mkdir -p $X
if [ "${MODE:-}" = sheets ]; then
  CUDA_VISIBLE_DEVICES=0 $PY $T/s1_select.py holdout $X 2>&1 | grep -v -i warn
  say "sheets in $X/sheets -- FACE REVIEW, then finalize"; exit 0
fi
[ "${MODE:-}" = rollouts ] || { say "MODE=sheets|rollouts"; exit 1; }
[ -s $X/index_merged.json ] || { say "no $X/index_merged.json (review + finalize first)"; exit 1; }
export ARRWM_BUNDLES=$X/index_merged.json
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$X/index_merged.json'))['rows'] if r['context_id'].startswith('fbx-')))"))   # reviewed extras only
say "${#CTX[@]} extra windows"
cd $A/code
declare -A CK=([es_init]=$A/ckpt/ode400_init.lean.pt [es_r1d_s400]=$(r1d_ckpt 400).lean.pt [es_r1d_s600]=$(r1d_ckpt 600).lean.pt [es_r1d_s800]=$(r1d_ckpt 800).lean.pt)
for TG in es_init es_r1d_s400 es_r1d_s600 es_r1d_s800; do
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    [ ${#sub[@]} -eq 0 ] && continue
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "${CK[$TG]}" --tag $TG --contexts "${sub[@]}" --action RANDSEG \
        --seg-len 8 --seed 0 --last-chunk 82 --carn-commit off --out $O/long_x 2>&1 | grep --line-buffered -E "^\[long\]|Error|Traceback" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  say "$TG: $(ls $O/long_x/$TG/*_long.pt 2>/dev/null | wc -l) files"
done
SRC="real es_init es_r1d_s400 es_r1d_s600 es_r1d_s800"
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g $NUMA $PY $T/s0_faith.py extract $O/s0x/faith --index $X/index_merged.json --long-root $A/out/long $O/long_x \
      --sources $SRC --shard $g --nshard 4 2>&1 | grep -E "^\[faith\]|Error|Traceback" ) &
done; wait
CUDA_VISIBLE_DEVICES=0 $PY $T/s0_faith.py summary $O/s0x/faith --index $X/index_merged.json --sources $SRC \
  --compare es_r1d_s400:real es_r1d_s600:real es_init:real es_r1d_s400:es_r1d_s600 es_r1d_s600:es_r1d_s800 es_init:es_r1d_s600 \
  2>&1 | grep -v -i warn | tee $O/s0x/faith_report.txt
say "ALL DONE"
