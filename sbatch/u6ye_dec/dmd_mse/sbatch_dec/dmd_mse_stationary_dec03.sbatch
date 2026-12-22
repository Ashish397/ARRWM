#!/bin/bash
# Dec-03 stationary job: final-model (no_gan) DMD recipe from the MSE ODE checkpoint.
# 8 nodes x 4 GPUs, one ride per rank = global batch 32, 200 steps.
#
# One allocation, two phases:
#   1. GATE  - the same recipe from the KL checkpoint (the final model's own
#              parent), stopped after step 21. dmd_err and gt_dist at steps
#              6/11/16/21 must match the August run (job 6181509) within
#              DMD_GATE_TOL (default 5% relative). Writes state/GATE_PASS or
#              state/GATE_FAIL. On fail or unreadable log: exit, no training.
#   2. TRAIN - only after a pass: the stationary run from the MSE checkpoint,
#              August arguments apart from paths and the ODE checkpoint.
#
# Submit (from anywhere):
#   sbatch /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/dmd_mse_stationary_dec03.sbatch
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dmdmse-s200
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/dmd_mse/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/dmd_mse/slurm/%x_%j.out

set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/dmd_mse_env.sh
cd "$DMD_CODE"
mkdir -p "$DMD_CAMP/logs" "$DMD_STATE"

J=$SLURM_JOB_ID
RESTART=${SLURM_RESTART_COUNT:-0}
TOL=${DMD_GATE_TOL:-0.05}
WRAP=sbatch/dec/run_phase3_stationary_definitive_8node.sbatch
GATE_LOG=$DMD_CAMP/logs/gate_klinit_j${J}.log
MSE_LOG=$DMD_CAMP/logs/stationary_mseinit_j${J}.log
MSE_LOGDIR=$DMD_CODE/logs/dmd10k_${DMD_STAT_DARM}
MSE_RUN_DIR=$MSE_LOGDIR/dmd10k_${DMD_STAT_DARM}_j${J}
# Gate-only extras, appended last. They change when the run stops and whether
# it writes a checkpoint, nothing else (max_steps is only the loop bound).
GATE_EXTRA="max_steps=22 checkpoint_interval=999999 save_full_checkpoint=false"

say() { echo "[DMD-MSE-S200 $(date -u +%FT%TZ) j$J r$RESTART] $*"; }
# DMD_ARGCHECK_ONLY=1: run the guards, input check and argument check, then
# stop before any GPU work (login-node test; set SLURM_JOB_ID and SLURM_NNODES by hand).
ARGCHECK=${DMD_ARGCHECK_ONLY:-0}
die() { say "ABORT: $*"; [ "$ARGCHECK" = 1 ] || echo "$(date -u +%FT%TZ) job=$J restart=$RESTART $*" >> "$DMD_STATE/STATIONARY_ABORTED"; exit 1; }

say "start nodes=${SLURM_NNODES:-?} nodelist=${SLURM_JOB_NODELIST:-?}"
[ "$ARGCHECK" = 1 ] || echo "$(date -u +%FT%TZ) stationary job=$J restart=$RESTART nodes=${SLURM_JOB_NODELIST:-?}" >> "$DMD_STATE/ATTEMPTS.log"
[ "${SLURM_NNODES:-0}" -eq 8 ] || die "need exactly 8 nodes, got ${SLURM_NNODES:-unset}"

# ---- guards against silent re-runs ----------------------------------------
if [ -s "$MSE_RUN_DIR/phase1_step0000200.pt" ]; then
  say "step-200 checkpoint of this job already exists; nothing to do"; exit 0
fi
OTHER=$(ls -d "$MSE_LOGDIR"/*/phase1_step0000200.pt 2>/dev/null | head -n 1 || true)
if [ -n "$OTHER" ] && [ "${DMD_FORCE:-0}" != 1 ]; then
  die "an MSE-init stationary run is already complete: $OTHER (set DMD_FORCE=1 to run another)"
fi
# The launcher itself only retries failures in the first 25 minutes. A step-100
# checkpoint (about 45 minutes in) from an earlier start of THIS job means the
# job was requeued after real progress: do not restart from scratch unasked.
if [ -e "$MSE_RUN_DIR/phase1_step0000100.pt" ] && [ "${DMD_ALLOW_LATE_RESTART:-0}" != 1 ]; then
  die "requeued after the MSE run had passed step 100; refusing to restart from scratch (resubmit to rerun, or DMD_ALLOW_LATE_RESTART=1)"
fi

# ---- inputs, code hash, argument check ------------------------------------
dmd_check_inputs || die "missing or wrong inputs (see above)"
SRCMD5=$(dmd_srcmd5)
say "srcmd5=$SRCMD5"

print_last_wins() {  # $1 = DARM, $2 = ODE checkpoint, $3 = extra overrides
  ( dmd_clean_env
    export PHASE3_PRINT_ONLY=1 PHASE3_AXIS=no_gan PHASE3_DARM_OVERRIDE="$1" ODE_CKPT="$2"
    [ -n "$3" ] && export PHASE3_EXTRA_OVERRIDES="$3"
    bash "$WRAP" 2>&1 | grep -a '^\[P3-8N\] last_wins=\[' | tail -n 1 )
}
EXPECT=$DMD_CAMP/expected/last_wins_stationary.txt
[ -s "$EXPECT" ] || die "missing $EXPECT"
LW_MSE=$(print_last_wins "$DMD_STAT_DARM" "$DMD_ODE_MSE" "")
LW_GATE=$(print_last_wins "$DMD_GATE_DARM" "$DMD_ODE_KL" "$GATE_EXTRA")
[ "$LW_MSE" = "$(cat "$EXPECT")" ] || die "MSE-run arguments differ from the verified August set ($EXPECT)"
[ "$LW_GATE" = "${LW_MSE%\]}$GATE_EXTRA]" ] || die "gate arguments are not the MSE-run arguments plus [$GATE_EXTRA]"
say "argument check passed"
if [ "$ARGCHECK" = 1 ]; then say "argcheck-only: stopping before any GPU work"; exit 0; fi

# ---- phase 1: reproduction gate -------------------------------------------
if [ -s "$DMD_STATE/GATE_PASS" ] && grep -q "srcmd5=$SRCMD5" "$DMD_STATE/GATE_PASS"; then
  say "gate already passed for this code (state/GATE_PASS); skipping"
else
  [ -e "$DMD_STATE/GATE_FAIL" ] && mv "$DMD_STATE/GATE_FAIL" "$DMD_STATE/GATE_FAIL.prev_$(date -u +%Y%m%dT%H%M%S)"
  say "GATE: KL checkpoint, real recipe, stop after step 21 -> $GATE_LOG"
  ( dmd_clean_env
    export PHASE3_AXIS=no_gan PHASE3_DARM_OVERRIDE="$DMD_GATE_DARM" ODE_CKPT="$DMD_ODE_KL"
    export PHASE3_EXTRA_OVERRIDES="$GATE_EXTRA"
    bash "$WRAP" ) 2>&1 | tee -a "$GATE_LOG"
  rc=${PIPESTATUS[0]}
  say "gate launcher returned rc=$rc"
  if dmd_requeue_requested "$GATE_LOG"; then say "launcher requested a requeue; waiting to be requeued"; sleep 180; exit 1; fi
  "$DMD_PY" "$DMD_CAMP/gate_check.py" --log "$GATE_LOG" --state-dir "$DMD_STATE" \
      --tol "$TOL" --job "$J" --srcmd5 "$SRCMD5" --launcher-rc "$rc"
  grc=$?
  if [ "$grc" -ne 0 ] || [ ! -s "$DMD_STATE/GATE_PASS" ]; then
    say "GATE FAILED (gate_check rc=$grc). No training. See $DMD_STATE/GATE_FAIL"
    exit 1
  fi
  say "GATE PASSED:"; cat "$DMD_STATE/GATE_PASS"
fi

# ---- between phases: make sure the GPUs are empty --------------------------
say "draining GPUs before the MSE run"
dmd_drain_gpus || say "continuing; the launcher's own in-allocation retry covers a leftover"
sleep 30

# ---- phase 2: the MSE-init stationary run ---------------------------------
[ "$(dmd_srcmd5)" = "$SRCMD5" ] || die "training sources changed during the gate"
say "TRAIN: MSE checkpoint, 200 steps -> $MSE_LOG ; run dir $MSE_RUN_DIR"
echo "$(date -u +%FT%TZ) stationary-train-launch job=$J restart=$RESTART" >> "$DMD_STATE/ATTEMPTS.log"
( dmd_clean_env
  export PHASE3_AXIS=no_gan PHASE3_DARM_OVERRIDE="$DMD_STAT_DARM" ODE_CKPT="$DMD_ODE_MSE"
  bash "$WRAP" ) 2>&1 | tee -a "$MSE_LOG"
rc=${PIPESTATUS[0]}
say "train launcher returned rc=$rc"
if dmd_requeue_requested "$MSE_LOG"; then say "launcher requested a requeue; waiting to be requeued"; sleep 180; exit 1; fi

CK=$MSE_RUN_DIR/phase1_step0000200.pt
if [ "$rc" -eq 0 ] && [ -s "$CK" ] && "$DMD_PY" -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).namelist()' "$CK"; then
  { echo "date=$(date -u +%FT%TZ) job=$J srcmd5=$SRCMD5"
    echo "checkpoint=$CK"
    echo "bytes=$(stat -c %s "$CK")"
    echo "ode_checkpoint=$DMD_ODE_MSE"; } > "$DMD_STATE/STATIONARY_DONE"
  WD=$(dmd_wandb_dir_from_log "$MSE_LOG")
  [ -n "$WD" ] && "$DMD_PY" "$DMD_CAMP/extract_wandb_history.py" "$WD" \
      --out "$DMD_CAMP/logs/stationary_mseinit_j${J}_history.tsv" | tail -n 45
  say "DONE: $CK"
  exit 0
fi
echo "$(date -u +%FT%TZ) job=$J rc=$rc checkpoint_missing_or_unreadable=$CK" >> "$DMD_STATE/STATIONARY_FAILED"
say "FAILED: rc=$rc, no usable step-200 checkpoint"
[ "$rc" -ne 0 ] && exit "$rc"
exit 1
