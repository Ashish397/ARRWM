#!/bin/bash
# Four per-node workers claim the 32 direct-relocation shards after phase one.
set -uo pipefail

ROOT=/projects/u6ye/u6qf/ode14e_straggler
CODE=$ROOT/runtime/ARRWM
OUT=$ROOT/tf_ablation/eval_step500/scoring
CLAIMS=$OUT/direct_relocation_claims
PY=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
test -f "$OUT/logs/PHASE1_COMPLETE" || exit 1
mkdir -p "$CLAIMS" "$OUT/markers"
export ARR="$CODE" PANEL32_EVAL_CONFIG="$OUT/panel32_ode_step500_eval_config.json"
export FLEET30S_MODELS=ours_no_gan,lingbot,dreamx,matrixgame2,minwm,yume5b,ours_kl4rung,ours_mse4rung
export PYTHONPATH="$CODE/grids/eval:$CODE/code_release${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$CODE"

rc=0
offset=$((RANDOM % 32))
while true; do
  shard=""
  for i in $(seq 0 31); do
    candidate=$(((offset + i) % 32))
    [ -f "$OUT/markers/direct_relocation_shard${candidate}.COMPLETE" ] && continue
    [ -d "$CLAIMS/shard${candidate}" ] && continue
    if mkdir "$CLAIMS/shard${candidate}" 2>/dev/null; then shard=$candidate; break; fi
  done
  [ -n "$shard" ] || break
  log="$OUT/logs/direct_relocation_shard${shard}.log"
  if "$PY" grids/eval/panel32_direct_relocation_shard.py \
      --out "$OUT" --shard-index "$shard" --shard-count 32 >"$log" 2>&1; then
    touch "$OUT/markers/direct_relocation_shard${shard}.COMPLETE"
  else
    touch "$OUT/markers/direct_relocation_shard${shard}.FAILED"
    rc=1
  fi
  offset=$(((shard + 1) % 32))
done
exit "$rc"
