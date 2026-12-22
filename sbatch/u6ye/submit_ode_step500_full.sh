#!/bin/bash
# Resume or submit both step-500 rollout fleets, then idempotently attach the
# full scoring DAG. No allocation other than brics.u6ye is referenced.
set -euo pipefail
: "${ODE_ROOT:=/projects/u6ye/u6qf/ode14e_straggler}"
: "${ODE_CODE:=${ODE_ROOT}/runtime/ARRWM}"
CODE=$ODE_CODE
ROOT=$ODE_ROOT
STATE=$ROOT/eval_step500_panel32/generation_jobs.env
mkdir -p "$ROOT/eval_step500_panel32" "$ROOT/runtime/slurm"
touch "$STATE"
# shellcheck source=/dev/null
source "$STATE"

job_usable() {
  local id=${1:-} row
  [ -n "$id" ] || return 1
  row=$(squeue -h -j "$id" -o '%a|%T' 2>/dev/null) || return 1
  printf '%s\n' "$row" | grep -Eq \
    '^brics\.u6ye\|(PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED)$'
}

marker_count() {
  local arm=$1
  local dir="$ROOT/eval_step500_${arm}/shard_markers"
  if [ -d "$dir" ]; then
    find "$dir" -maxdepth 1 -type f -name '*.COMPLETE' -size +0c | wc -l
  else
    echo 0
  fi
}

missing_array_spec() {
  local marker_arm=$1 dir="$ROOT/eval_step500_${marker_arm}/shard_markers"
  local actions=(F FR R BR B BL L FL N) missing=() ai node index
  for ai in "${!actions[@]}"; do
    for node in 0 1 2 3 4 5 6 7; do
      if [ ! -s "$dir/${actions[$ai]}.node${node}.COMPLETE" ]; then
        index=$((ai * 8 + node))
        missing+=("$index")
      fi
    done
  done
  local IFS=,
  echo "${missing[*]}"
}

record() {
  local key=$1 value=$2 temp="${STATE}.tmp.$$"
  grep -v "^${key}=" "$STATE" >"$temp" || true
  printf '%s=%q\n' "$key" "$value" >>"$temp"
  mv "$temp" "$STATE"
  printf -v "$key" '%s' "$value"
}

ensure_generation() {
  local state_var=$1 arm=$2 marker_arm=$3 old_id=$4
  local current=${!state_var:-}
  if [ "$(marker_count "$marker_arm")" -eq 72 ]; then
    printf -v "$state_var" '%s' ''
    echo "$arm rollout fleet already has all 72 node markers" >&2
    return
  fi
  if ! job_usable "$current"; then
    if job_usable "$old_id"; then
      current=$old_id
    else
      missing=$(missing_array_spec "$marker_arm")
      [ -n "$missing" ] || { printf -v "$state_var" '%s' ''; return; }
      current=$(sbatch --parsable --job-name="ode500-${marker_arm}" \
        --array="${missing}%48" \
        --export="ALL,ARM=${arm}" "$CODE/sbatch/u6ye/ode_step500_panel32_node_array.sbatch")
      current=${current%%;*}
    fi
    record "$state_var" "$current"
  fi
  printf -v "$state_var" '%s' "$current"
}

ensure_generation GEN_KL_JOB local_kl kl 6853372
ensure_generation GEN_MSE_JOB pointwise_mse mse 6853373
export GEN_KL_JOB GEN_MSE_JOB
"$CODE/sbatch/u6ye/submit_ode_step500_evaluation.sh"
cat "$STATE"
