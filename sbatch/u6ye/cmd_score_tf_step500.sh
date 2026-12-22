#!/bin/bash
# Run the complete automated detector pass inside the retained U6YE holders.
set -uo pipefail

ROOT=/projects/u6ye/u6qf/ode14e_straggler
CODE=$ROOT/runtime/ARRWM
OUT=$ROOT/tf_ablation/eval_step500/scoring
SETUP=$CODE/sbatch/u6ye/tf_step500_eval_setup.sh
METRIC_WORKER=$CODE/sbatch/u6ye/tf_step500_metric_claim_worker.sh
DIRECT_WORKER=$CODE/sbatch/u6ye/tf_step500_direct_relocation_worker.sh
mkdir -p "$OUT/logs" "$OUT/markers"

wait_for_marker() {
  local success=$1 failure=$2 label=$3
  while [ ! -f "$success" ]; do
    if [ -f "$failure" ]; then echo "$label failed" >&2; return 1; fi
    sleep 20
  done
}

# One holder validates all 576 media/sidecar pairs and builds the manifests.
if [ ! -f "$OUT/logs/SETUP_COMPLETE" ]; then
  if mkdir "$OUT/setup.lock" 2>/dev/null; then
    if bash "$SETUP" >"$OUT/logs/setup_holder.log" 2>&1; then
      : # setup writes SETUP_COMPLETE only after every assertion passes
    else
      touch "$OUT/logs/SETUP_FAILED"
    fi
  else
    wait_for_marker "$OUT/logs/SETUP_COMPLETE" "$OUT/logs/SETUP_FAILED" setup || exit 1
  fi
fi
test -f "$OUT/logs/SETUP_COMPLETE" || exit 1

pids=()
for gpu in 0 1 2 3; do
  TF_METRIC_GPU=$gpu bash "$METRIC_WORKER" &
  pids+=("$!")
done
local_rc=0
for pid in "${pids[@]}"; do wait "$pid" || local_rc=1; done

# Every task is independent, but phase one needs all 320 shards merged.
while true; do
  complete=$(find "$OUT/markers" -maxdepth 1 -type f -name '*.COMPLETE' \
    ! -name 'direct_relocation_*' | wc -l)
  failed=$(find "$OUT/markers" -maxdepth 1 -type f -name '*.FAILED' \
    ! -name 'direct_relocation_*' | wc -l)
  [ "$failed" -eq 0 ] || exit 1
  [ "$complete" -eq 320 ] && break
  sleep 20
done
test "$local_rc" -eq 0 || exit 1

export ODE_EVAL_OUT=$OUT
if [ ! -f "$OUT/logs/PHASE1_COMPLETE" ]; then
  if mkdir "$OUT/phase1.lock" 2>/dev/null; then
    if bash "$CODE/sbatch/u6ye/ode_step500_eval_phase1.sbatch" \
        >"$OUT/logs/phase1_holder.log" 2>&1; then
      :
    else
      touch "$OUT/logs/PHASE1_FAILED"
    fi
  else
    wait_for_marker "$OUT/logs/PHASE1_COMPLETE" "$OUT/logs/PHASE1_FAILED" phase1 || exit 1
  fi
fi
test -f "$OUT/logs/PHASE1_COMPLETE" || exit 1

pids=()
for _ in 0 1 2 3; do bash "$DIRECT_WORKER" & pids+=("$!"); done
local_rc=0
for pid in "${pids[@]}"; do wait "$pid" || local_rc=1; done
while true; do
  complete=$(find "$OUT/markers" -maxdepth 1 -type f \
    -name 'direct_relocation_shard*.COMPLETE' | wc -l)
  failed=$(find "$OUT/markers" -maxdepth 1 -type f \
    -name 'direct_relocation_shard*.FAILED' | wc -l)
  [ "$failed" -eq 0 ] || exit 1
  [ "$complete" -eq 32 ] && break
  sleep 20
done
test "$local_rc" -eq 0 || exit 1

if [ ! -f "$OUT/logs/PRE_ADJUDICATION_COMPLETE" ]; then
  if mkdir "$OUT/pre_adjudication.lock" 2>/dev/null; then
    if bash "$CODE/sbatch/u6ye/ode_step500_eval_pre_adjudication.sbatch" \
        >"$OUT/logs/pre_adjudication_holder.log" 2>&1; then
      :
    else
      touch "$OUT/logs/PRE_ADJUDICATION_FAILED"
    fi
  else
    wait_for_marker "$OUT/logs/PRE_ADJUDICATION_COMPLETE" \
      "$OUT/logs/PRE_ADJUDICATION_FAILED" pre-adjudication || exit 1
  fi
fi

case "/tmp/arrwm_tf500metrics_${SLURM_JOB_ID:-local}_$(hostname)" in
  /tmp/arrwm_tf500metrics_*)
    find /tmp -maxdepth 1 -type d \
      -name "arrwm_tf500metrics_${SLURM_JOB_ID:-local}_$(hostname)_g*" \
      -exec find {} -xdev -depth -delete \; 2>/dev/null || true
    ;;
esac
test -f "$OUT/logs/PRE_ADJUDICATION_COMPLETE"
