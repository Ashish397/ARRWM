#!/bin/bash
# Shard the eight-model six-family direct relocation panel across u6ye nodes.
#SBATCH --job-name=ode500-direct-reloc
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/%x_%A_%a.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/%x_%A_%a.err

set -euo pipefail

PY=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
export PATH="$(dirname "$PY"):$PATH"
CODE=/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM
OUT=${ODE_EVAL_OUT:-/projects/u6ye/u6qf/ode14e_straggler/eval_step500_panel32}
CONFIG=$OUT/panel32_ode_step500_eval_config.json
SHARDS=32
BATCH=${SLURM_ARRAY_TASK_ID:?array task required}
test "$BATCH" -lt 8
test -f "$OUT/logs/PHASE1_COMPLETE"

export ARR="$CODE"
export PANEL32_EVAL_CONFIG="$CONFIG"
export FLEET30S_MODELS=ours_no_gan,lingbot,dreamx,matrixgame2,minwm,yume5b,ours_kl4rung,ours_mse4rung
export PYTHONPATH="$CODE/grids/eval:$CODE/code_release${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$CODE"

pids=()
for lane in 0 1 2 3; do
  shard=$((BATCH * 4 + lane))
  "$PY" grids/eval/panel32_direct_relocation_shard.py \
    --out "$OUT" --shard-index "$shard" --shard-count "$SHARDS" \
    >"$OUT/logs/direct_relocation_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" -eq 0
echo "ODE500_DIRECT_RELOCATION_BATCH_COMPLETE batch=$BATCH $(date -Is)"
