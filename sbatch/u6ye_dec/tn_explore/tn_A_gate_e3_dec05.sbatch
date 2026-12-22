#!/bin/bash
# Dec-05 job A, 8 nodes: R0 then E3.
#   R0 (gate): the paper's stationary no_gan recipe from the KL ODE checkpoint, steps 1-21; dmd_err/gt_dist at
#      steps 6/11/16/21 must match the August run (job 6181509) within 5% (Dec-03 gate_check.py). Always run.
#      Fail or unreadable: exit 1, no E3 (E1/E2 are chained afterok and are then cancelled).
#   E3: the same recipe and checkpoint with stat_anchor_loss_weight=0.0 (no TN). Run to the step-100
#      checkpoint, then a watcher stops it. Compare with the August stationary step-100 checkpoint.
#      E3 collapsing or failing is a RESULT: the job still exits 0 once the gate has passed.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-A-gate-e3
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:15:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out

set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_explore_env.sh
cd "$DMD_CODE"
mkdir -p "$TN_CAMP/logs" "$TN_STATE"
J=$SLURM_JOB_ID
WRAP=sbatch/dec/run_phase3_stationary_definitive_8node.sbatch
GATE_LOG=$TN_CAMP/logs/R0_gate_klinit_j${J}.log
E3_LOG=$TN_CAMP/logs/E3_stationary_notn_j${J}.log
E3_RUN_DIR=$DMD_CODE/logs/dmd10k_${TN_E3_DARM}/dmd10k_${TN_E3_DARM}_j${J}
E3_CK=$E3_RUN_DIR/phase1_step0000100.pt
GATE_EXTRA="max_steps=22 checkpoint_interval=999999 save_full_checkpoint=false"
say() { echo "[TN-A $(date -u +%FT%TZ) j$J] $*"; }
ARGCHECK=${DMD_ARGCHECK_ONLY:-0}
die() { say "ABORT: $*"; [ "$ARGCHECK" = 1 ] || echo "$(date -u +%FT%TZ) job=$J $*" >> "$TN_STATE/A_ABORTED"; exit 1; }

say "start nodes=${SLURM_NNODES:-?} nodelist=${SLURM_JOB_NODELIST:-?}"
[ "${SLURM_NNODES:-0}" -eq 8 ] || die "need exactly 8 nodes, got ${SLURM_NNODES:-unset}"
[ -e "$TN_STATE/E3_DONE" ] && [ "${DMD_FORCE:-0}" != 1 ] && die "state/E3_DONE exists already"
dmd_check_inputs || die "missing or wrong inputs"
SRCMD5=$(dmd_srcmd5); say "srcmd5=$SRCMD5"

print_last_wins() {  # $1 DARM, $2 ODE ckpt, $3 extra
  ( dmd_clean_env
    export PHASE3_PRINT_ONLY=1 PHASE3_AXIS=no_gan PHASE3_DARM_OVERRIDE="$1" ODE_CKPT="$2"
    [ -n "$3" ] && export PHASE3_EXTRA_OVERRIDES="$3"
    bash "$WRAP" 2>&1 | grep -a '^\[P3-8N\] last_wins=\[' | tail -n 1 )
}
EXPECT=$DEC03_CAMP/expected/last_wins_stationary.txt
[ -s "$EXPECT" ] || die "missing $EXPECT"
LW_BASE=$(print_last_wins "$TN_E3_DARM" "$DMD_ODE_KL" "")
LW_GATE=$(print_last_wins "$TN_GATE_DARM" "$DMD_ODE_KL" "$GATE_EXTRA")
LW_E3=$(print_last_wins "$TN_E3_DARM" "$DMD_ODE_KL" "$TN_E3_EXTRA")
[ "$LW_BASE" = "$(cat "$EXPECT")" ] || die "paper-recipe arguments differ from the verified August set ($EXPECT)"
[ "$LW_GATE" = "${LW_BASE%\]}$GATE_EXTRA]" ] || die "gate arguments are not the recipe plus [$GATE_EXTRA]"
[ "$LW_E3" = "${LW_BASE%\]}$TN_E3_EXTRA]" ] || die "E3 arguments are not the recipe plus [$TN_E3_EXTRA]"
say "argument check passed (E3 = August recipe + [$TN_E3_EXTRA])"
if [ "$ARGCHECK" = 1 ]; then say "argcheck-only: stopping before any GPU work"; exit 0; fi

# ---- R0: reproduction gate (always run) ----
say "R0: KL checkpoint, paper recipe, stop after step 21 -> $GATE_LOG"
( dmd_clean_env
  export PHASE3_AXIS=no_gan PHASE3_DARM_OVERRIDE="$TN_GATE_DARM" ODE_CKPT="$DMD_ODE_KL"
  export PHASE3_EXTRA_OVERRIDES="$GATE_EXTRA"
  bash "$WRAP" ) 2>&1 | tee -a "$GATE_LOG"
rc=${PIPESTATUS[0]}; say "gate launcher rc=$rc"
"$DMD_PY" "$DEC03_CAMP/gate_check.py" --log "$GATE_LOG" --state-dir "$TN_STATE" \
    --tol 0.05 --job "$J" --srcmd5 "$SRCMD5" --launcher-rc "$rc"
grc=$?
if [ "$grc" -ne 0 ] || [ ! -s "$TN_STATE/GATE_PASS" ]; then
  say "R0 FAILED (gate_check rc=$grc). No E3; E1/E2 will be cancelled by the dependency."; exit 1
fi
say "R0 PASSED:"; cat "$TN_STATE/GATE_PASS"

say "draining GPUs before E3"; dmd_drain_gpus || say "continuing; launcher retry covers a leftover"; sleep 30
[ "$(dmd_srcmd5)" = "$SRCMD5" ] || { say "training sources changed during the gate; skipping E3"; exit 0; }

# ---- E3: stationary no-TN to the step-100 checkpoint ----
say "E3: KL checkpoint, recipe + [$TN_E3_EXTRA], stop at step-100 checkpoint -> $E3_LOG ; run dir $E3_RUN_DIR"
tn_watch_ckpt "$E3_CK" "$TN_STATE/E3_DONE" "$J" &
WATCH=$!
( dmd_clean_env
  export PHASE3_AXIS=no_gan PHASE3_DARM_OVERRIDE="$TN_E3_DARM" ODE_CKPT="$DMD_ODE_KL"
  export PHASE3_EXTRA_OVERRIDES="$TN_E3_EXTRA" PHASE3_MAX_REQUEUE=0
  bash "$WRAP" ) 2>&1 | tee -a "$E3_LOG"
rc=${PIPESTATUS[0]}
sleep 5; kill "$WATCH" 2>/dev/null || true
WD=$(dmd_wandb_dir_from_log "$E3_LOG")
[ -n "$WD" ] && "$DMD_PY" "$DEC03_CAMP/extract_wandb_history.py" "$WD" --out "$TN_CAMP/logs/E3_stationary_notn_j${J}_history.tsv" | tail -n 30
if [ -s "$TN_STATE/E3_DONE" ]; then say "E3 DONE: $E3_CK"
else say "E3 ended without a complete step-100 checkpoint (launcher rc=$rc); this is recorded as a result"
     echo "$(date -u +%FT%TZ) job=$J rc=$rc latest=$(ls "$E3_RUN_DIR"/phase1_step*.pt 2>/dev/null | tail -n 1)" >> "$TN_STATE/E3_ENDED_EARLY"; fi
exit 0
