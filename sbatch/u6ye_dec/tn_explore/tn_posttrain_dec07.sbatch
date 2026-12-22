#!/bin/bash
# Dec-07 Step B (user-approved): GAN post-training of the FINISHED paper model. Resumes the paper's own rolling run
# (phase3_rolling_definitive_4n_no_gan_gbs16_3008_commitgan_rehab, job 6185458) at step 1000 with the August rolling recipe
# + the fixed GAN (+ the TN level chosen in Step A), and stops once phase1_step0001200.pt is complete. Matched control: the same
# run's own step-1200 checkpoint (200 more steps, same recipe, no GAN). Refuses to start without GATE_PASS for the code md5.
#   sbatch --export=ALL,TN_ARM=P1 tn_posttrain_dec07.sbatch          (P1 extra = $TN_P1_EXTRA in tn_explore_env.sh)
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-post
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=03:30:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out

set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_explore_env.sh
cd "$DMD_CODE"
mkdir -p "$TN_CAMP/logs" "$TN_STATE"
: "${TN_ARM:?submit with --export=ALL,TN_ARM=P1|P2}"
case "$TN_ARM" in
  P1) ARM_DARM=$TN_P1_DARM; EXTRA=$TN_P1_EXTRA ;;
  P2) ARM_DARM=$TN_P2_DARM; EXTRA=$TN_P2_EXTRA ;;
  *) echo "TN_ARM must be P1 or P2"; exit 2 ;;
esac
[ -n "${EXTRA:-}" ] && [ -n "${ARM_DARM:-}" ] || { echo "TN_${TN_ARM}_DARM / TN_${TN_ARM}_EXTRA not set in tn_explore_env.sh"; exit 2; }
J=$SLURM_JOB_ID
WRAP=sbatch/dec/run_phase3_rolling_definitive_4node.sbatch
LOG=$TN_CAMP/logs/${TN_ARM}_posttrain_j${J}.log
RUN_DIR=$DMD_CODE/logs/dmd10k_${ARM_DARM}/dmd10k_${ARM_DARM}_j${J}
CK=$RUN_DIR/phase1_step0001200.pt
DONE=$TN_STATE/${TN_ARM}_DONE
say() { echo "[TN-$TN_ARM $(date -u +%FT%TZ) j$J] $*"; }
ARGCHECK=${DMD_ARGCHECK_ONLY:-0}
die() { say "ABORT: $*"; [ "$ARGCHECK" = 1 ] || echo "$(date -u +%FT%TZ) job=$J $*" >> "$TN_STATE/${TN_ARM}_ABORTED"; exit 1; }

say "start nodes=${SLURM_NNODES:-?} nodelist=${SLURM_JOB_NODELIST:-?}"
[ "${SLURM_NNODES:-0}" -eq 4 ] || die "need exactly 4 nodes, got ${SLURM_NNODES:-unset}"
[ -e "$DONE" ] && [ "${DMD_FORCE:-0}" != 1 ] && die "$DONE exists already"
[ "$(md5sum "$TN_PAPER_ROLL_CK" 2>/dev/null | cut -c1-32)" = "$TN_PAPER_ROLL_MD5" ] || die "paper step-1000 checkpoint missing or md5 mismatch: $TN_PAPER_ROLL_CK"
PARENT_DARM_OVR=$TN_PAPER_ROLL_DARM
TN_PARENT_JOB=$TN_PAPER_ROLL_JOB
TN_PARENT_CK=$TN_PAPER_ROLL_CK
[ -s "$TN_PARENT_CK" ] || die "parent checkpoint missing: $TN_PARENT_CK"
dmd_check_inputs || die "missing or wrong inputs"
SRCMD5=$(dmd_srcmd5); say "srcmd5=$SRCMD5"
if [ "$ARGCHECK" != 1 ]; then
  grep -q "srcmd5=$SRCMD5" "$TN_STATE/GATE_PASS" 2>/dev/null || die "no R0 GATE_PASS for this code (srcmd5=$SRCMD5)"
fi

set_run_env() {
  dmd_clean_env
  export PHASE3_AXIS=no_gan PHASE3_PARENT_JOB="$TN_PARENT_JOB" PHASE3_PARENT_STEP_OVERRIDE=1000
  export PHASE3_DARM_OVERRIDE="$ARM_DARM" ODE_CKPT="$DMD_ODE_KL" PHASE3_MAX_REQUEUE=0
  if [ -n "$PARENT_DARM_OVR" ]; then export PHASE3_PARENT_DARM_OVERRIDE="$PARENT_DARM_OVR"; fi
}
EXPECT=$DEC03_CAMP/expected/last_wins_rolling.txt
[ -s "$EXPECT" ] || die "missing $EXPECT"
LW=$( set_run_env; export PHASE3_PRINT_ONLY=1 PHASE3_EXTRA_OVERRIDES="$EXTRA"
      bash "$WRAP" 2>&1 | grep -a '^\[P3-ROLL-4N\] last_wins=\[' | tail -n 1 )
EXP=$(cat "$EXPECT")
[ "$LW" = "${EXP%\]}$EXTRA]" ] || die "arguments are not the August rolling set plus [$EXTRA]"
PCK=$( set_run_env; export PHASE3_PRINT_ONLY=1; bash "$WRAP" 2>&1 | grep -a -o '/scratch[^ ]*phase1_step0001000.pt' | head -n 1 )
say "argument check passed ($TN_ARM = August rolling recipe + [$EXTRA]); launcher parent=$PCK"
[ -z "$PCK" ] || [ "$PCK" = "$TN_PARENT_CK" ] || die "launcher would resume $PCK, expected $TN_PARENT_CK"
if [ "$ARGCHECK" = 1 ]; then say "argcheck-only: stopping before any GPU work"; exit 0; fi

tn_watch_ckpt "$CK" "$DONE" "$J" &
WATCH=$!
CWATCH=""
if [ "$TN_ARM" = C ] || [ "$TN_ARM" = CW ] || [ "$TN_ARM" = CNI ] || [ "$TN_ARM" = CWP ] || [ "$TN_ARM" = CWNI ]; then
  # Dec-06: confirm early that CARN really trains (fn_tf_loss > 0, fn_tf_skipped = 0 in the offline wandb file);
  # if >= 3 logged CARN rows show no training, stop the job instead of spending the full branch.
  ( while sleep 120; do
      wd=$(dmd_wandb_dir_from_log "$LOG"); [ -n "$wd" ] || continue
      out=$("$DMD_PY" "$TN_CAMP/carn_smoke_check.py" "$wd" "$DEC03_CAMP/extract_wandb_history.py" 2>&1 | tail -n 1)
      seen=$(echo "$out" | sed -n 's/.*rows_with_carn_keys=\([0-9]*\).*/\1/p'); ok=$(echo "$out" | sed -n 's/.*rows_trained=\([0-9]*\).*/\1/p')
      if [ "${ok:-0}" -ge 1 ]; then echo "$(date -u +%FT%TZ) job=$J $out" > "$TN_STATE/${TN_ARM}_CARN_TRAINING_OK"; say "CARN training confirmed: $out"; exit 0; fi
      if [ "${seen:-0}" -ge 3 ]; then echo "$(date -u +%FT%TZ) job=$J $out" > "$TN_STATE/${TN_ARM}_CARN_NOT_TRAINING"; say "CARN NOT training ($out); stopping"
        for s in $(squeue -h -s -j "$J" -o '%i' 2>/dev/null | grep -v -E '\.(batch|extern|interactive)$'); do scancel "$s" || true; done; exit 0; fi
    done ) &
  CWATCH=$!
fi
if true; then
  GCK_EXTRA=""; [ "$TN_ARM" = G3NI ] && GCK_EXTRA="--no-project"
  # Dec-07: confirm the fixed GAN is live and CARN stays inert. CARN training -> stop at once; no pass by step ~1060
  # (D from 1000, G from 1020) -> stop.
  ( while sleep 120; do
      wd=$(dmd_wandb_dir_from_log "$LOG"); [ -n "$wd" ] || continue
      out=$("$DMD_PY" "$TN_CAMP/gan_check.py" "$wd" "$DEC03_CAMP/extract_wandb_history.py" $GCK_EXTRA 2>&1); rcg=$?
      last=$(echo "$out" | grep -a 'GAN-CHECK step=' | tail -n 1 | sed -n 's/.*step=\([0-9]*\).*/\1/p')
      if [ $rcg -eq 0 ]; then echo "$(date -u +%FT%TZ) job=$J $(echo "$out" | tail -n 2 | tr '\n' ' ')" > "$TN_STATE/${TN_ARM}_GAN_OK"; say "GAN fix live: $(echo "$out" | tail -n 2 | tr '\n' ' ')"; exit 0; fi
      if [ $rcg -eq 1 ] || [ "${last:-0}" -ge 1060 ]; then echo "$(date -u +%FT%TZ) job=$J rc=$rcg last=$last $(echo "$out" | tail -n 3 | tr '\n' ' ')" > "$TN_STATE/${TN_ARM}_GAN_FAILED"
        say "GAN check failed (rc=$rcg last_step=$last); stopping"
        for s in $(squeue -h -s -j "$J" -o '%i' 2>/dev/null | grep -v -E '\.(batch|extern|interactive)$'); do scancel "$s" || true; done; exit 0; fi
    done ) &
  CWATCH=$!
fi
say "POST: resume $TN_PARENT_CK -> $RUN_DIR ; stop at step 1200 ; log $LOG"
( set_run_env; export PHASE3_EXTRA_OVERRIDES="$EXTRA"; bash "$WRAP" ) 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
sleep 5; kill "$WATCH" 2>/dev/null || true; [ -n "$CWATCH" ] && kill "$CWATCH" 2>/dev/null || true
WD=$(dmd_wandb_dir_from_log "$LOG")
[ -n "$WD" ] && "$DMD_PY" "$DEC03_CAMP/extract_wandb_history.py" "$WD" --out "$TN_CAMP/logs/${TN_ARM}_rolling_branch_j${J}_history.tsv" | tail -n 20
if [ -s "$DONE" ]; then say "DONE: $CK"; ls -l "$RUN_DIR"/phase1_step*.pt; exit 0; fi
echo "$(date -u +%FT%TZ) job=$J rc=$rc latest=$(ls "$RUN_DIR"/phase1_step*.pt 2>/dev/null | tail -n 1)" >> "$TN_STATE/${TN_ARM}_ENDED_EARLY"
say "ended before step 1200 (rc=$rc); recorded as a result"
exit 0
