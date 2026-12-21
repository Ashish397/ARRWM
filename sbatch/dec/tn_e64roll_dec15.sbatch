#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-e64roll
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:15:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-15 eval-64 (user): run 1d, no CARN, no G, no TN at s1000 on the 64 held-out windows (bundles/eval64_dec15_index.json),
# TRUE actions, 60 s, NO pinning (--seed-chunks 3 --kv-chunks 7 --sink 0), one model per GPU. Rollouts only; videos +
# heavy metrics in a second job together with the Gaussian run once it finishes.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/eval64_dec15_index.json
say() { echo "[TN-E64ROLL $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
RIDES=($(python3 -c "import json; print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
say "${#RIDES[@]} rides"
L=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n
declare -A CK=([r1d]=$(r1d_ckpt 1000).lean.pt
  [nocarn]=${L}_R1d_NOCARN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOCARN_dec15_j9424212/phase1_step0001000.pt.lean.pt
  [nog]=${L}_R1d_NOG_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOG_dec15_j9423735/phase1_step0001000.pt.lean.pt
  [notn]=${L}_R1d_NOTN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOTN_dec15_j9436237/phase1_step0001000.pt.lean.pt)
for m in r1d nocarn nog notn; do [ -s ${CK[$m]} ] || { say "missing ${CK[$m]}"; exit 1; }; done
g=0
for m in r1d nocarn nog notn; do
  ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt ${CK[$m]} --tag e64_${m}_s1000 \
      --contexts "${RIDES[@]}" --action TRUE --gen-chunks 80 --seed 0 --carn-commit off --out $A/out/long \
      --seed-chunks 3 --kv-chunks 7 --sink 0 2>&1 | grep --line-buffered -E "^\[long\].*chunks [0-9]+s|Error|Traceback" | sed -u "s/^/[$m] /" ) &
  g=$((g + 1))
done; wait
for m in r1d nocarn nog notn; do say "$m files=$(ls $A/out/long/e64_${m}_s1000/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"; done
say "ROLLOUTS DONE"
