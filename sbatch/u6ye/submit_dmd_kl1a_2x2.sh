#!/bin/bash
# Idempotently submit four parallel stationary jobs and their four matching
# afterok rolling continuations, all to brics.u6ye.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/dmd_kl1a_2x2_env.sh"
"$HERE/dmd_kl1a_2x2_preflight.sh"
mkdir -p "$DMD_CAMPAIGN" "$DMD_CAMPAIGN/slurm"

LOCK="$DMD_CAMPAIGN/.submit.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "submission lock already held: $LOCK" >&2
  exit 1
fi
trap 'rmdir "$LOCK"' EXIT
touch "$DMD_STATE"
# shellcheck source=/dev/null
source "$DMD_STATE"

record() {
  local key=$1 value=$2 temp="${DMD_STATE}.tmp.$$"
  grep -v "^${key}=" "$DMD_STATE" >"$temp" || true
  printf '%s=%q\n' "$key" "$value" >>"$temp"
  mv "$temp" "$DMD_STATE"
  printf -v "$key" '%s' "$value"
}

arms=(commit_tn commit_tn_internalize commit_tn_gan commit_tn_internalize_gan)

job_is_live() {
  local job=$1 row
  [ -n "$job" ] || return 1
  row=$(squeue -h -j "$job" -o '%a|%T|%r') || {
    echo "unable to query Slurm job $job" >&2
    exit 1
  }
  case "$row" in
    *DependencyNeverSatisfied*) return 1 ;;
    brics.u6ye\|PENDING*|brics.u6ye\|RUNNING*|brics.u6ye\|CONFIGURING*|brics.u6ye\|COMPLETING*|brics.u6ye\|SUSPENDED*|brics.u6ye\|REQUEUED*) return 0 ;;
    *) return 1 ;;
  esac
}

stationary_checkpoint() {
  local arm=$1 job=$2
  printf '%s/dmd10k_kl1a_s200_%s_u6ye/dmd10k_kl1a_s200_%s_u6ye_j%s/phase1_step0000200.pt' \
    "$DMD_LOG_ROOT" "$arm" "$arm" "$job"
}

rolling_checkpoint() {
  local arm=$1 job=$2 step
  step=$(printf '%07d' "${DMD_ROLLING_STEPS:-5000}")
  printf '%s/dmd10k_kl1a_roll_%s_u6ye/dmd10k_kl1a_roll_%s_u6ye_j%s/phase1_step%s.pt' \
    "$DMD_LOG_ROOT" "$arm" "$arm" "$job" "$step"
}

declare -A stationary_jobs

# Submit/recover the complete stationary phase before recording any rolling
# continuation. A saved job id is reused only while it is live or when its
# exact step-200 checkpoint exists.
for arm in "${arms[@]}"; do
  key=$(printf '%s' "$arm" | tr '[:lower:]' '[:upper:]')
  svar="STATIONARY_${key}"
  station=${!svar:-}
  if [ -n "$station" ]; then
    if [ -s "$(stationary_checkpoint "$arm" "$station")" ]; then
      echo "stationary complete arm=$arm job=$station"
    elif job_is_live "$station"; then
      echo "stationary live arm=$arm job=$station"
    else
      echo "stationary stale arm=$arm job=$station; resubmitting"
      station=
    fi
  fi
  if [ -z "$station" ]; then
    station=$(sbatch --parsable --job-name="s200-${arm}" \
      --export="ALL,DMD_ARM=${arm}" "$HERE/dmd_kl1a_2x2_stationary.sbatch")
    station=${station%%;*}
    record "$svar" "$station"
  fi
  stationary_jobs[$arm]=$station
done

# Each rolling run consumes only its matched stationary checkpoint. If that
# checkpoint already exists, no historical Slurm dependency is needed;
# otherwise afterok prevents the rolling job from starting early.
for arm in "${arms[@]}"; do
  key=$(printf '%s' "$arm" | tr '[:lower:]' '[:upper:]')
  rval="ROLLING_${key}"
  station=${stationary_jobs[$arm]}
  rolling=${!rval:-}
  if [ -n "$rolling" ]; then
    if [ -s "$(rolling_checkpoint "$arm" "$rolling")" ]; then
      echo "rolling complete arm=$arm job=$rolling"
    elif job_is_live "$rolling"; then
      echo "rolling live arm=$arm job=$rolling"
    else
      echo "rolling stale arm=$arm job=$rolling; resubmitting"
      rolling=
    fi
  fi
  if [ -z "$rolling" ]; then
    submit_args=(--parsable --job-name="roll-${arm}")
    if [ ! -s "$(stationary_checkpoint "$arm" "$station")" ]; then
      submit_args+=(--dependency="afterok:${station}")
    fi
    rolling=$(sbatch "${submit_args[@]}" \
      --export="ALL,DMD_ARM=${arm},DMD_STATIONARY_JOB=${station}" \
      "$HERE/dmd_kl1a_2x2_rolling.sbatch")
    rolling=${rolling%%;*}
    record "$rval" "$rolling"
  fi
done

echo "KL1A_DMD_2X2_SUBMITTED"
cat "$DMD_STATE"
