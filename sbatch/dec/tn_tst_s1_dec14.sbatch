#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-tst-s1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 conddisc TESTER Stage 1 (D-only; the generator is FROZEN at run-1d step STEP, nothing is trained but D heads).
#  1. 240 training-pool windows (run-1d scene shares; 192 train / 48 val, ride-disjoint), recorded actions
#  2. frozen-G rollouts: gen_long --action REC, 34 chunks (= training depth cap), eval engine path, CARN off
#  3. loss-path decode (decode_chunk_with_context K=6) of real futures / rollouts / v_ctx frames + CLIP/DINO labels;
#     + the 17 held-out eval rides from the existing es_r1d_sSTEP rollouts (offsets to 60 s, report only)
#  4. three D heads on identical batches: cond_warm (Stage-2 setting), uncond_warm (control), cond_fresh (run-1e setting)
#  5. verdict vs the pre-registered thresholds (s1_report.py)
# Frames here are NEVER rendered or shown (training-pool windows are not face-reviewed).
#   sbatch --export=ALL,STEP=600 tn_tst_s1_dec14.sbatch     (STEP = the Stage-2 resume step chosen after Stage 0)
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TST-S1 $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
STEP=${STEP:-600}
S1=/scratch/u6ye/as1748.u6ye/conddisc_test/s1_s$STEP          # ~22 GB (frames + rollouts): scratch, not /projects
mkdir -p $S1 $O/s1_s$STEP
CK=$(r1d_ckpt $STEP).lean.pt
[ -s "$CK" ] || { say "no lean ckpt $CK"; exit 1; }
DI=$O/s0/d_r1d_s$STEP.pt
if [ ! -s "$DI" ]; then
  $PY -c "
import torch,sys; ck=torch.load(sys.argv[1],map_location='cpu',mmap=True,weights_only=False)
torch.save({'pixel_gan':{k:v.clone() for k,v in ck['pixel_gan'].items()},'pixel_gan_optimizer':ck['pixel_gan_optimizer'],'step':int(sys.argv[3])},sys.argv[2])" "$(r1d_ckpt $STEP)" "$DI" "$STEP"
fi
[ -s "$DI" ] || { say "no D state $DI"; exit 1; }
# 1 select
[ -s $S1/index.json ] || CUDA_VISIBLE_DEVICES=0 $PY $T/s1_select.py train $S1 --n 240 2>&1 | grep -v -i warn | tail -5
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$S1/index.json'))['rows']))"))
say "${#CTX[@]} windows"
# 2 frozen-G rollouts with recorded actions
cd $A/code
pids=()
for g in 0 1 2 3; do
  sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
  ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 ARRWM_BUNDLES=$S1/index.json $PY gen_long.py --ckpt "$CK" --tag gen --contexts "${sub[@]}" \
      --action REC --action-file $S1/rec_actions.json --seed 0 --last-chunk 36 --carn-commit off --out $S1/long 2>&1 \
      | grep --line-buffered -E "Error|Traceback" | sed -u "s/^/[gen g$g] /" ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
say "rollouts: $(ls $S1/long/gen/*_long.pt 2>/dev/null | wc -l)"
# 3 decode (+ eval rides from the existing 60 s RANDSEG rollouts of the same checkpoint, GPU 3 after its shard)
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g $NUMA $PY $T/s1_decode.py $S1 --index $S1/index.json --long-dir $S1/long/gen --shard $g --nshard 4 2>&1 \
      | grep -E "Error|Traceback|shard done|missing|short" | sed -u "s/^/[dec g$g] /"
    if [ $g -eq 3 ]; then
      CUDA_VISIBLE_DEVICES=3 $NUMA $PY $T/s1_decode.py $S1 --index $A/bundles/evalset_dec12_index.json --long-dir $A/out/long/es_r1d_s$STEP \
          --action RANDSEG --every 8 --n-lat 240 --split-name evalset --with-future-only 2>&1 | grep -E "Error|Traceback|shard done|missing"
    fi ) &
done
wait
say "frames: $(ls $S1/frames/*.pt | wc -l) rides; $(du -sh $S1 | cut -f1)"
# 4 three D heads, identical batches (same seed); results -> $S1/s1_results
i=0
for v in cond_warm uncond_warm cond_fresh; do
  ( CUDA_VISIBLE_DEVICES=$i $NUMA $PY $T/s1_train_d.py $S1 --variant $v --init $DI --updates 1000 --eval-at 0 50 100 200 500 1000 2>&1 \
      | grep -v -i warn | sed -u "s/^/[$v] /" | tee $O/s1_s$STEP/$v.log | grep -E "upd (0|50|100|200|500|1000) acc|upd (0|50|100|200|500|1000) \||done|Error|Traceback" ) &
  i=$((i + 1))
done
wait
cp $S1/s1_results/*.json $O/s1_s$STEP/
$PY $T/s1_report.py $S1 2>&1 | grep -v -i warn | tee $O/s1_s$STEP/verdict.txt
say "ALL DONE ($O/s1_s$STEP/verdict.txt)"
