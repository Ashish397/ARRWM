#!/bin/bash
# Dec-03 rolling job: continues the MSE-init stationary step-200 checkpoint.
# 4 nodes x 4 GPUs = global batch 16. Arguments are those of the August
# survivor run (wandb hx839t1r, job 6185458) apart from paths and the ODE
# checkpoint; max_steps stays 5000 as in August.
#
# The parent checkpoint is linked into the new run directory and auto_resume
# picks it up (same mechanism as August). A watcher ends the job once
# phase1_step0001000.pt exists, has had a stable size for 3 minutes and is a
# complete file; checkpoints 400/600/800/1000 are all kept.
#
# Submit after the stationary job <S>:
#   sbatch --dependency=afterok:<S> --kill-on-invalid-dep=yes \
#          --export=ALL,DMD_STATIONARY_JOB=<S> \
#          /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/dmd_mse_rolling_dec03.sbatch
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dmdmse-roll
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=09:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/dmd_mse/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/dmd_mse/slurm/%x_%j.out

set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/dmd_mse_env.sh
cd "$DMD_CODE"
mkdir -p "$DMD_CAMP/logs" "$DMD_STATE"
: "${DMD_STATIONARY_JOB:?submit with --export=ALL,DMD_STATIONARY_JOB=<stationary job id>}"

J=$SLURM_JOB_ID
RESTART=${SLURM_RESTART_COUNT:-0}
PARENT_JOB=$DMD_STATIONARY_JOB
WRAP=sbatch/dec/run_phase3_rolling_definitive_4node.sbatch
ROLL_LOG=$DMD_CAMP/logs/rolling_mseinit_j${J}.log
ROLL_LOGDIR=$DMD_CODE/logs/dmd10k_${DMD_ROLL_DARM}
ROLL_RUN_DIR=$ROLL_LOGDIR/dmd10k_${DMD_ROLL_DARM}_j${J}
PARENT_CK=$DMD_CODE/logs/dmd10k_${DMD_STAT_DARM}/dmd10k_${DMD_STAT_DARM}_j${PARENT_JOB}/phase1_step0000200.pt
FINAL_CK=$ROLL_RUN_DIR/phase1_step0001000.pt
DONE=$DMD_STATE/DONE_STEP1000

say() { echo "[DMD-MSE-ROLL $(date -u +%FT%TZ) j$J r$RESTART] $*"; }
# DMD_ARGCHECK_ONLY=1: run the guards, input check and argument check, then
# stop before any GPU work (login-node test; set SLURM_JOB_ID and SLURM_NNODES by hand).
ARGCHECK=${DMD_ARGCHECK_ONLY:-0}
die() { say "ABORT: $*"; [ "$ARGCHECK" = 1 ] || echo "$(date -u +%FT%TZ) job=$J restart=$RESTART $*" >> "$DMD_STATE/ROLLING_ABORTED"; exit 1; }

say "start nodes=${SLURM_NNODES:-?} nodelist=${SLURM_JOB_NODELIST:-?} parent_job=$PARENT_JOB"
[ "${SLURM_NNODES:-0}" -eq 4 ] || die "need exactly 4 nodes, got ${SLURM_NNODES:-unset}"
[ -s "$PARENT_CK" ] || [ "$ARGCHECK" = 1 ] || die "parent checkpoint missing: $PARENT_CK"
if [ -e "$DONE" ] && [ "${DMD_FORCE:-0}" != 1 ]; then
  die "state/DONE_STEP1000 already exists ($(head -n 1 "$DONE")); set DMD_FORCE=1 to run another"
fi
LATEST=$(ls "$ROLL_RUN_DIR"/phase1_step*.pt 2>/dev/null | sort | tail -n 1 || true)
[ "$ARGCHECK" = 1 ] || echo "$(date -u +%FT%TZ) rolling job=$J restart=$RESTART parent=$PARENT_JOB resumes_from=${LATEST:-parent-step-200} nodes=${SLURM_JOB_NODELIST:-?}" >> "$DMD_STATE/ATTEMPTS.log"
case "$LATEST" in
  ""|*phase1_step0000200.pt) ;;
  *) say "NOTE: this start resumes mid-run from $LATEST (the August run had no restart before step 1000)"
     echo "$(date -u +%FT%TZ) job=$J restart=$RESTART resumed_from=$LATEST" >> "$DMD_STATE/ROLLING_RESUMED_MIDRUN" ;;
esac

dmd_check_inputs || die "missing or wrong inputs (see above)"
SRCMD5=$(dmd_srcmd5)
say "srcmd5=$SRCMD5"
if [ -s "$DMD_STATE/STATIONARY_DONE" ] && ! grep -q "srcmd5=$SRCMD5" "$DMD_STATE/STATIONARY_DONE"; then
  die "training sources changed since the stationary run (see state/STATIONARY_DONE)"
fi

set_run_env() {
  dmd_clean_env
  export PHASE3_AXIS=no_gan PHASE3_PARENT_JOB="$PARENT_JOB"
  export PHASE3_PARENT_DARM_OVERRIDE="$DMD_STAT_DARM" PHASE3_DARM_OVERRIDE="$DMD_ROLL_DARM"
  export ODE_CKPT="$DMD_ODE_MSE"
}
EXPECT=$DMD_CAMP/expected/last_wins_rolling.txt
[ -s "$EXPECT" ] || die "missing $EXPECT"
LW=$( set_run_env; export PHASE3_PRINT_ONLY=1
      bash "$WRAP" 2>&1 | grep -a '^\[P3-ROLL-4N\] last_wins=\[' | tail -n 1 )
[ "$LW" = "$(cat "$EXPECT")" ] || die "rolling arguments differ from the verified August set ($EXPECT)"
say "argument check passed"
if [ "$ARGCHECK" = 1 ]; then say "argcheck-only: stopping before any GPU work"; exit 0; fi

# ---- watcher: stop the job once the step-1000 checkpoint is complete -------
watch_step1000() {
  local last=-1 since=0 sz now s
  while :; do
    sleep 30
    [ -f "$FINAL_CK" ] || continue
    sz=$(stat -c %s "$FINAL_CK" 2>/dev/null || echo -1); now=$(date +%s)
    if [ "$sz" != "$last" ]; then last=$sz; since=$now; continue; fi
    [ $((now - since)) -ge 180 ] || continue
    [ "$sz" -gt 1000000000 ] || continue
    if ! "$DMD_PY" -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).namelist()' "$FINAL_CK" 2>/dev/null; then
      last=-1; continue          # still being written
    fi
    { echo "date=$(date -u +%FT%TZ) job=$J parent_job=$PARENT_JOB srcmd5=$SRCMD5"
      echo "checkpoint=$FINAL_CK"
      echo "bytes=$sz"
      ls -l "$ROLL_RUN_DIR"/phase1_step*.pt; } > "$DONE" 2>&1
    cp "$DONE" "$ROLL_RUN_DIR/DONE_STEP1000"
    say "step-1000 checkpoint complete ($sz bytes); stopping the training step"
    for s in $(squeue -h -s -j "$J" -o '%i' 2>/dev/null | grep -v -E '\.(batch|extern|interactive)$'); do
      scancel "$s" || true
    done
    sleep 150
    say "training step did not end by itself; cancelling the job"
    scancel "$J"
    return
  done
}
watch_step1000 &
WATCH_PID=$!

say "ROLL: resume $PARENT_CK -> $ROLL_RUN_DIR ; log $ROLL_LOG"
( set_run_env; bash "$WRAP" ) 2>&1 | tee -a "$ROLL_LOG"
rc=${PIPESTATUS[0]}
say "rolling launcher returned rc=$rc"

if [ -s "$DONE" ]; then
  kill "$WATCH_PID" 2>/dev/null || true
  WD=$(dmd_wandb_dir_from_log "$ROLL_LOG")
  [ -n "$WD" ] && "$DMD_PY" "$DMD_CAMP/extract_wandb_history.py" "$WD" \
      --out "$DMD_CAMP/logs/rolling_mseinit_j${J}_history.tsv" | tail -n 25
  say "DONE: step 1000 reached; checkpoints:"; ls -l "$ROLL_RUN_DIR"/phase1_step*.pt
  exit 0
fi
if dmd_requeue_requested "$ROLL_LOG"; then say "launcher requested a requeue; waiting to be requeued"; sleep 180; fi
kill "$WATCH_PID" 2>/dev/null || true
echo "$(date -u +%FT%TZ) job=$J rc=$rc latest=$(ls "$ROLL_RUN_DIR"/phase1_step*.pt 2>/dev/null | sort | tail -n 1)" >> "$DMD_STATE/ROLLING_FAILED"
say "FAILED before step 1000: rc=$rc"
[ "$rc" -ne 0 ] && exit "$rc"
exit 1
