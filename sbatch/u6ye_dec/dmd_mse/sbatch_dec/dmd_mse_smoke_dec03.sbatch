#!/bin/bash
# Dec-03 one-node smoke for the MSE-init DMD run (about 10 minutes).
# Runs the launcher's own PHASE3_SMOKE path: full model/loss/geometry, a few
# optimiser steps, no checkpoint, world size 4. It checks environment, paths,
# strict load of the MSE checkpoint, data and memory. It is NOT a matched run.
#   SMOKE_PHASE=stationary (default) | rolling
#   rolling smoke starts fresh from the MSE checkpoint at context depth 4;
#   it exercises the rolling loop but not the resume-from-step-200 path.
#
#   sbatch /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/dmd_mse_smoke_dec03.sbatch
#   sbatch --export=ALL,SMOKE_PHASE=rolling /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/dmd_mse_smoke_dec03.sbatch
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dmdmse-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/dmd_mse/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/dmd_mse/slurm/%x_%j.out

set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/dmd_mse_env.sh
cd "$DMD_CODE"
mkdir -p "$DMD_CAMP/logs" "$DMD_STATE"
PHASE=${SMOKE_PHASE:-stationary}
STEPS=${SMOKE_STEPS:-6}
J=$SLURM_JOB_ID
LOG=$DMD_CAMP/logs/smoke_${PHASE}_mseinit_j${J}.log
say() { echo "[DMD-MSE-SMOKE $(date -u +%FT%TZ) j$J] $*"; }

dmd_check_inputs || { say "missing or wrong inputs"; exit 1; }
say "srcmd5=$(dmd_srcmd5) phase=$PHASE steps=$STEPS"
case "$PHASE" in
  stationary) WRAP=sbatch/dec/run_phase3_stationary_definitive_8node.sbatch ;;
  rolling)    WRAP=sbatch/dec/run_phase3_rolling_definitive_4node.sbatch ;;
  *) say "SMOKE_PHASE must be stationary or rolling"; exit 2 ;;
esac
( dmd_clean_env
  export PHASE3_AXIS=no_gan PHASE3_SMOKE=1 PHASE3_SMOKE_MAX_STEPS="$STEPS"
  export PHASE3_EXPECTED_NODES=1 PHASE3_MAX_INPLACE_ATTEMPTS=2 PHASE3_MAX_REQUEUE=0
  export PHASE3_DARM_OVERRIDE="phase3_${PHASE}_smoke_1n_no_gan_mseinit_dec03"
  export ODE_CKPT="$DMD_ODE_MSE"
  bash "$WRAP" ) 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
NSTEP=$(grep -a -c '\[rank 0\] INFO \[ActionForcing\] step=' "$LOG" || true)
if [ "$rc" -eq 0 ] && [ "$NSTEP" -ge 1 ]; then
  say "SMOKE_OK phase=$PHASE step_lines=$NSTEP"
  grep -a '\[rank 0\] INFO \[ActionForcing\] step=' "$LOG" | tail -n 3
  echo "$(date -u +%FT%TZ) job=$J phase=$PHASE step_lines=$NSTEP" >> "$DMD_STATE/SMOKE_OK"
  exit 0
fi
say "SMOKE_FAILED phase=$PHASE rc=$rc step_lines=$NSTEP"
grep -a -E 'Error|Traceback|MISSING|missing' "$LOG" | tail -n 15
echo "$(date -u +%FT%TZ) job=$J phase=$PHASE rc=$rc" >> "$DMD_STATE/SMOKE_FAILED"
[ "$rc" -ne 0 ] && exit "$rc"
exit 1
