#!/bin/bash
# Dec-05 one-node smokes for the TN exploration, run back to back (about 30-40 min in total):
#   S1 stationary + stat_anchor_loss_weight=0.0      (E3 path)
#   S2 rolling    + stat_anchor_loss_weight=0.0      (E1 path; fresh from KL ODE at depth 4, not the resume path)
#   S3 rolling    + stat_anchor_mode=seed_anchor     (E2 path)
# Launcher's own PHASE3_SMOKE path: full model/losses, a few optimiser steps, no checkpoint. Not matched runs.
# Exit 0 only if all three produce step lines and the launcher returns 0.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out

set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_explore_env.sh
cd "$DMD_CODE"
mkdir -p "$TN_CAMP/logs" "$TN_STATE"
J=$SLURM_JOB_ID
say() { echo "[TN-SMOKE $(date -u +%FT%TZ) j$J] $*"; }
dmd_check_inputs || { say "missing or wrong inputs"; exit 1; }
say "srcmd5=$(dmd_srcmd5)"
fail=0
run_smoke() {  # $1 name, $2 phase, $3 extra
  local name=$1 phase=$2 extra=$3 wrap log rc n
  case "$phase" in
    stationary) wrap=sbatch/dec/run_phase3_stationary_definitive_8node.sbatch ;;
    rolling)    wrap=sbatch/dec/run_phase3_rolling_definitive_4node.sbatch ;;
  esac
  log=$TN_CAMP/logs/smoke_${name}_j${J}.log
  say "$name: $phase + [$extra]"
  ( dmd_clean_env
    export PHASE3_AXIS=no_gan PHASE3_SMOKE=1 PHASE3_SMOKE_MAX_STEPS=6
    export PHASE3_EXPECTED_NODES=1 PHASE3_MAX_INPLACE_ATTEMPTS=2 PHASE3_MAX_REQUEUE=0
    export PHASE3_DARM_OVERRIDE="phase3_${phase}_smoke_1n_no_gan_${name}_dec05"
    export ODE_CKPT="$DMD_ODE_KL" PHASE3_EXTRA_OVERRIDES="$extra"
    bash "$wrap" ) 2>&1 | tee -a "$log"
  rc=${PIPESTATUS[0]}
  n=$(grep -a -c '\[rank 0\] INFO \[ActionForcing\] step=' "$log" || true)
  if [ "$rc" -eq 0 ] && [ "$n" -ge 1 ] && grep -a -q -- "$extra" "$log"; then
    say "$name OK step_lines=$n"; grep -a '\[rank 0\] INFO \[ActionForcing\] step=' "$log" | tail -n 2
    echo "$(date -u +%FT%TZ) job=$J $name step_lines=$n" >> "$TN_STATE/SMOKE_OK"
  else
    say "$name FAILED rc=$rc step_lines=$n"; grep -a -E 'Error|Traceback' "$log" | tail -n 12
    echo "$(date -u +%FT%TZ) job=$J $name rc=$rc" >> "$TN_STATE/SMOKE_FAILED"; fail=1
  fi
  dmd_drain_gpus >/dev/null 2>&1 || true
}
run_smoke s1notn stationary "$TN_E3_EXTRA"
run_smoke s2notn rolling "$TN_E1_EXTRA"
run_smoke s3seedanchor rolling "$TN_E2_EXTRA"
[ "$fail" -eq 0 ] && { say "ALL SMOKES OK"; exit 0; }
say "SMOKE FAILURE: the chained runs will be cancelled"; exit 1
