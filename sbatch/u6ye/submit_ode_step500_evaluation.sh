#!/bin/bash
# Submit the complete parallel u6ye scoring DAG after both rollout arrays.
set -euo pipefail

: "${ODE_ROOT:=/projects/u6ye/u6qf/ode14e_straggler}"
: "${ODE_CODE:=${ODE_ROOT}/runtime/ARRWM}"
: "${ODE_EVAL_OUT:=${ODE_ROOT}/eval_step500_panel32}"
CODE=$ODE_CODE
STATE=$ODE_EVAL_OUT/submitted_jobs.env
GEN_KL=${GEN_KL_JOB-6853372}
GEN_MSE=${GEN_MSE_JOB-6853373}
mkdir -p "$(dirname "$STATE")"

if [ -s "$STATE" ]; then
  stored_pre=$(awk -F= '$1=="PRE_ADJUDICATION_JOB" {print $2}' "$STATE")
  pre_marker="$ODE_EVAL_OUT/logs/PRE_ADJUDICATION_COMPLETE"
  pre_row=$(squeue -h -j "$stored_pre" -o '%a|%r' 2>/dev/null | head -1 || true)
  if [ -s "$pre_marker" ] || {
       [[ "$pre_row" == brics.u6ye\|* ]] &&
       [ "${pre_row#*|}" != DependencyNeverSatisfied ];
     }; then
    echo "ODE step-500 scoring DAG was already submitted:"
    cat "$STATE"
    exit 0
  fi
  stale="${STATE}.stale.$(date +%Y%m%dT%H%M%S)"
  mv "$STATE" "$stale"
  echo "archived terminal/stale scoring DAG state at $stale" >&2
fi

deps=()
[ -n "$GEN_KL" ] && deps+=("$GEN_KL")
[ -n "$GEN_MSE" ] && deps+=("$GEN_MSE")
setup_args=(--parsable)
if [ "${#deps[@]}" -gt 0 ]; then
  dependency=$(IFS=:; echo "${deps[*]}")
  setup_args+=(--dependency="afterok:${dependency}")
fi

setup=$(sbatch "${setup_args[@]}" \
  "$CODE/sbatch/u6ye/ode_step500_eval_setup.sbatch")
setup=${setup%%;*}

submit_metric() {
  local task=$1 shards=$2 throttle=$3 name=$4
  local batches=$((shards / 4))
  local job
  job=$(sbatch --parsable --dependency="afterok:${setup}" \
    --job-name="$name" --array="0-$((batches - 1))%${throttle}" \
    --export="ALL,METRIC_TASK=${task},SHARD_COUNT=${shards}" \
    "$CODE/sbatch/u6ye/ode_step500_eval_metric_array.sbatch")
  echo "${job%%;*}"
}

cpu=$(submit_metric cpu 32 8 ode500-cpu)
style=$(submit_metric style 32 8 ode500-style)
control=$(submit_metric control 32 8 ode500-control)
geometry=$(submit_metric geometry 64 16 ode500-geometry)
conjuration=$(submit_metric conjuration-audit 64 16 ode500-conj-audit)
conjuration_full=$(submit_metric conjuration-full-window 64 16 ode500-conj-full)
longreloc=$(submit_metric longreloc 32 8 ode500-longreloc)

phase1=$(sbatch --parsable \
  --dependency="afterok:${cpu}:${style}:${control}:${geometry}:${conjuration}:${conjuration_full}:${longreloc}" \
  "$CODE/sbatch/u6ye/ode_step500_eval_phase1.sbatch")
phase1=${phase1%%;*}
direct=$(sbatch --parsable --dependency="afterok:${phase1}" \
  --array="0-7%8" "$CODE/sbatch/u6ye/ode_step500_direct_relocation_array.sbatch")
direct=${direct%%;*}
preadjudication=$(sbatch --parsable --dependency="afterok:${direct}" \
  "$CODE/sbatch/u6ye/ode_step500_eval_pre_adjudication.sbatch")
preadjudication=${preadjudication%%;*}

temporary="${STATE}.tmp.$$"
cat >"$temporary" <<EOF
GEN_KL_JOB=$GEN_KL
GEN_MSE_JOB=$GEN_MSE
SETUP_JOB=$setup
CPU_JOB=$cpu
STYLE_JOB=$style
CONTROL_JOB=$control
GEOMETRY_JOB=$geometry
CONJURATION_JOB=$conjuration
CONJURATION_FULL_WINDOW_JOB=$conjuration_full
LONG_RELOCATION_JOB=$longreloc
PHASE1_JOB=$phase1
DIRECT_RELOCATION_JOB=$direct
PRE_ADJUDICATION_JOB=$preadjudication
EOF
mv "$temporary" "$STATE"
cat "$STATE"
