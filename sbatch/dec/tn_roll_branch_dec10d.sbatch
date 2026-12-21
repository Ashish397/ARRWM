#!/bin/bash
# Dec-10 copy (+ arm A6SMK, online-critic smoke) of the Dec-09 copy of tn_roll_branch_dec05.sbatch + arms CG1A51G2/CG1A51G4 (new file so the running CG1A4G launcher is untouched)
# Dec-05 E1 / E2, 4 nodes: rolling branch from the paper model's August stationary step-200 checkpoint
# (job 6181509), the August rolling no_gan recipe (Dec-03 expected/last_wins_rolling.txt) plus ONE change:
#   TN_ARM=E1: stat_anchor_loss_weight=0.0          (no TN)
#   TN_ARM=E2: stat_anchor_mode=seed_anchor         (TN anchored to the 3 real seed chunks, not the rolling window)
#   TN_ARM=C:  carn_standalone_projector=true       (Dec-06: CARN actually trains with the GAN off; TN stays on)
# Stops once phase1_step0000400.pt is complete. Compare with the August rolling step-400 checkpoint (job 6185458).
# Refuses to start unless state/GATE_PASS (R0) names the current training-code md5.
#   sbatch --export=ALL,TN_ARM=E1 --dependency=afterok:<A> --kill-on-invalid-dep=yes tn_roll_branch_dec05.sbatch
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ad
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out

set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_explore_env.sh
# Dec-11: compile Inductor/Triton kernels IN each training process. On a cold compile cache the default worker pool
# put ~25-49 GB of extra CUDA memory on the ranks' GPUs (attempt-1 OOMs j9256778, j9269556; warm relaunches clean).
export TORCHINDUCTOR_COMPILE_THREADS=1
cd "$DMD_CODE"
mkdir -p "$TN_CAMP/logs" "$TN_STATE"
: "${TN_ARM:?submit with --export=ALL,TN_ARM=E1|E2|C|CW|CNI|CWP|REP|G2|G3|CWNI|G3W|G3NI|G3T2|G3T4|CG4|G3X2|CG2|CS4|CG1B|CG1A|CG1A22|CG1A31|CG1A32|CG1A41|CG1A42|CG1A51|G3N1|CG1A41N1|CG1A51N1|G3C4|CG1A41C4|CG1A4G|G3C5|CG1A41C5|CG1A51G2|CG1A51G4|A6SMK|A6|A6B|ADRS|ADRS2|ADRS3|ADRS4|ADRS5|ADPV2|ADPV|ADR}"
case "$TN_ARM" in
  E1) ARM_DARM=$TN_E1_DARM; EXTRA=$TN_E1_EXTRA ;;
  E2) ARM_DARM=$TN_E2_DARM; EXTRA=$TN_E2_EXTRA ;;
  C)  ARM_DARM=$TN_C_DARM;  EXTRA=$TN_C_EXTRA ;;
  CW) ARM_DARM=$TN_CW_DARM; EXTRA=$TN_CW_EXTRA ;;
  CNI) ARM_DARM=$TN_CNI_DARM; EXTRA=$TN_CNI_EXTRA ;;
  CWP) ARM_DARM=$TN_CWP_DARM; EXTRA=$TN_CWP_EXTRA ;;
  REP) ARM_DARM=$TN_REP_DARM; EXTRA=$TN_REP_EXTRA ;;
  G2) ARM_DARM=$TN_G2_DARM; EXTRA=$TN_G2_EXTRA ;;
  G3) ARM_DARM=$TN_G3_DARM; EXTRA=$TN_G3_EXTRA ;;
  CWNI) ARM_DARM=$TN_CWNI_DARM; EXTRA=$TN_CWNI_EXTRA ;;
  G3W) ARM_DARM=$TN_G3W_DARM; EXTRA=$TN_G3W_EXTRA ;;
  G3NI) ARM_DARM=$TN_G3NI_DARM; EXTRA=$TN_G3NI_EXTRA ;;
  G3T2) ARM_DARM=$TN_G3T2_DARM; EXTRA=$TN_G3T2_EXTRA ;;
  G3T4) ARM_DARM=$TN_G3T4_DARM; EXTRA=$TN_G3T4_EXTRA ;;
  CG4) ARM_DARM=$TN_CG4_DARM; EXTRA=$TN_CG4_EXTRA ;;
  G3X2) ARM_DARM=$TN_G3X2_DARM; EXTRA=$TN_G3X2_EXTRA ;;
  CG2) ARM_DARM=$TN_CG2_DARM; EXTRA=$TN_CG2_EXTRA ;;
  CS4) ARM_DARM=$TN_CS4_DARM; EXTRA=$TN_CS4_EXTRA ;;
  CG1B) ARM_DARM=$TN_CG1B_DARM; EXTRA=$TN_CG1B_EXTRA ;;
  CG1A) ARM_DARM=$TN_CG1A_DARM; EXTRA=$TN_CG1A_EXTRA ;;
  CG1A22) ARM_DARM=$TN_CG1A22_DARM; EXTRA=$TN_CG1A22_EXTRA ;;
  CG1A31) ARM_DARM=$TN_CG1A31_DARM; EXTRA=$TN_CG1A31_EXTRA ;;
  CG1A32) ARM_DARM=$TN_CG1A32_DARM; EXTRA=$TN_CG1A32_EXTRA ;;
  CG1A41) ARM_DARM=$TN_CG1A41_DARM; EXTRA=$TN_CG1A41_EXTRA ;;
  CG1A42) ARM_DARM=$TN_CG1A42_DARM; EXTRA=$TN_CG1A42_EXTRA ;;
  CG1A51) ARM_DARM=$TN_CG1A51_DARM; EXTRA=$TN_CG1A51_EXTRA ;;
  G3N1) ARM_DARM=$TN_G3N1_DARM; EXTRA=$TN_G3N1_EXTRA ;;
  CG1A41N1) ARM_DARM=$TN_CG1A41N1_DARM; EXTRA=$TN_CG1A41N1_EXTRA ;;
  CG1A51N1) ARM_DARM=$TN_CG1A51N1_DARM; EXTRA=$TN_CG1A51N1_EXTRA ;;
  G3C4) ARM_DARM=$TN_G3C4_DARM; EXTRA=$TN_G3C4_EXTRA; TN_PARENT_JOB=$TN_G3C4_PARENT_JOB; TN_PARENT_CK=$TN_G3C4_PARENT_CK; PARENT_DARM_OVR_C=$TN_G3C4_PARENT_DARM; PARENT_STEP_C=400 ;;
  G3C5) ARM_DARM=$TN_G3C5_DARM; EXTRA=$TN_G3C5_EXTRA; TN_PARENT_JOB=$TN_G3C5_PARENT_JOB; TN_PARENT_CK=$TN_G3C5_PARENT_CK; PARENT_DARM_OVR_C=$TN_G3C5_PARENT_DARM; PARENT_STEP_C=1000 ;;
  CG1A41C5) ARM_DARM=$TN_CG1A41C5_DARM; EXTRA=$TN_CG1A41C5_EXTRA; TN_PARENT_JOB=$TN_CG1A41C5_PARENT_JOB; TN_PARENT_CK=$TN_CG1A41C5_PARENT_CK; PARENT_DARM_OVR_C=$TN_CG1A41C5_PARENT_DARM; PARENT_STEP_C=1000 ;;
  CG1A4G) ARM_DARM=$TN_CG1A4G_DARM; EXTRA=$TN_CG1A4G_EXTRA ;;
  CG1A51G2) ARM_DARM=$TN_CG1A51G2_DARM; EXTRA=$TN_CG1A51G2_EXTRA ;;
  CG1A51G4) ARM_DARM=$TN_CG1A51G4_DARM; EXTRA=$TN_CG1A51G4_EXTRA ;;
  A6SMK) ARM_DARM=$TN_A6SMK_DARM; EXTRA=$TN_A6SMK_EXTRA ;;
  A6) ARM_DARM=$TN_A6_DARM; EXTRA=$TN_A6_EXTRA ;;
  A6B) ARM_DARM=$TN_A6B_DARM; EXTRA=$TN_A6B_EXTRA ;;
  ADRS) ARM_DARM=$TN_ADRS_DARM; EXTRA=$TN_ADRS_EXTRA ;;
  ADPV) ARM_DARM=$TN_ADPV_DARM; EXTRA=$TN_ADPV_EXTRA; TN_PARENT_JOB=$TN_PRB_PARENT_JOB; TN_PARENT_CK=$TN_PRB_PARENT_CK; PARENT_DARM_OVR_C=$TN_PRB_PARENT_DARM; PARENT_STEP_C=600 ;;
  ADRS3) ARM_DARM=$TN_ADRS3_DARM; EXTRA=$TN_ADRS3_EXTRA; TN_PARENT_JOB=$TN_ADRS3_PARENT_JOB; TN_PARENT_CK=$TN_ADRS3_PARENT_CK; PARENT_DARM_OVR_C=$TN_ADRS3_PARENT_DARM; PARENT_STEP_C=30 ;;
  ADRS5) ARM_DARM=$TN_ADRS5_DARM; EXTRA=$TN_ADRS5_EXTRA; TN_PARENT_JOB=$TN_ADRS5_PARENT_JOB; TN_PARENT_CK=$TN_ADRS5_PARENT_CK; PARENT_DARM_OVR_C=$TN_ADRS5_PARENT_DARM; PARENT_STEP_C=20 ;;
  ADRS4) ARM_DARM=$TN_ADRS4_DARM; EXTRA=$TN_ADRS4_EXTRA; TN_PARENT_JOB=$TN_ADRS4_PARENT_JOB; TN_PARENT_CK=$TN_ADRS4_PARENT_CK; PARENT_DARM_OVR_C=$TN_ADRS4_PARENT_DARM; PARENT_STEP_C=30 ;;
  ADPV2) ARM_DARM=$TN_ADPV2_DARM; EXTRA=$TN_ADPV2_EXTRA; TN_PARENT_JOB=$TN_ADRS2_PARENT_JOB; TN_PARENT_CK=$TN_ADRS2_PARENT_CK; PARENT_DARM_OVR_C=$TN_ADS_DARM; PARENT_STEP_C=200 ;;
  ADRS2) ARM_DARM=$TN_ADRS2_DARM; EXTRA=$TN_ADRS2_EXTRA; TN_PARENT_JOB=$TN_ADRS2_PARENT_JOB; TN_PARENT_CK=$TN_ADRS2_PARENT_CK; PARENT_DARM_OVR_C=$TN_ADS_DARM; PARENT_STEP_C=200 ;;
  ADR) ARM_DARM=$TN_ADR_DARM; EXTRA=$TN_ADR_EXTRA; TN_PARENT_JOB=${TN_ADR_PARENT_JOB:?set TN_ADR_PARENT_JOB}; TN_PARENT_CK=${TN_ADR_PARENT_CK:?set TN_ADR_PARENT_CK}; PARENT_DARM_OVR_C=$TN_ADS_DARM; PARENT_STEP_C=200 ;;
  CG1A41C4) ARM_DARM=$TN_CG1A41C4_DARM; EXTRA=$TN_CG1A41C4_EXTRA; TN_PARENT_JOB=$TN_CG1A41C4_PARENT_JOB; TN_PARENT_CK=$TN_CG1A41C4_PARENT_CK; PARENT_DARM_OVR_C=$TN_CG1A41C4_PARENT_DARM; PARENT_STEP_C=400 ;;
  *) echo "TN_ARM must be E1, E2, C, CW, CNI, CWP, REP, G2, G3, CWNI, G3W, G3NI, G3T2, G3T4, CG4, G3X2, CG2, CS4, CG1B, CG1A, CG1A22, CG1A31 or CG1A32"; exit 2 ;;
esac
J=$SLURM_JOB_ID
WRAP=sbatch/dec/run_phase3_rolling_definitive_4node.sbatch
LOG=$TN_CAMP/logs/${TN_ARM}_rolling_branch_j${J}.log
RUN_DIR=$DMD_CODE/logs/dmd10k_${ARM_DARM}/dmd10k_${ARM_DARM}_j${J}
# Dec-09: TN_NODES (default 4) and TN_STOP_STEP (default 400) for the 1-node, step-1200 runs
TN_NODES=${TN_NODES:-4}; TN_STOP_STEP=${TN_STOP_STEP:-400}
CK=$RUN_DIR/phase1_step$(printf "%07d" $TN_STOP_STEP).pt
DONE=$TN_STATE/${TN_ARM}_DONE
say() { echo "[TN-$TN_ARM $(date -u +%FT%TZ) j$J] $*"; }
ARGCHECK=${DMD_ARGCHECK_ONLY:-0}
die() { say "ABORT: $*"; [ "$ARGCHECK" = 1 ] || echo "$(date -u +%FT%TZ) job=$J $*" >> "$TN_STATE/${TN_ARM}_ABORTED"; exit 1; }

say "start nodes=${SLURM_NNODES:-?} nodelist=${SLURM_JOB_NODELIST:-?}"
[ "${SLURM_NNODES:-0}" -eq "$TN_NODES" ] || die "need exactly $TN_NODES nodes, got ${SLURM_NNODES:-unset}"
[ -e "$DONE" ] && [ "${DMD_FORCE:-0}" != 1 ] && die "$DONE exists already"
PARENT_DARM_OVR=""
if [ "$TN_ARM" = CW ] || [ "$TN_ARM" = CWP ] || [ "$TN_ARM" = CWNI ] || [ "$TN_ARM" = CG4 ] || [ "$TN_ARM" = CG2 ] || [ "$TN_ARM" = CS4 ]; then TN_PARENT_CK=$TN_CW_PARENT_CK; PARENT_DARM_OVR=$TN_CW_PARENT_DARM; fi
# Dec-09 continuation arms (G3C4 / CG1A41C4): resume another run's step-400 checkpoint
[ -n "${PARENT_DARM_OVR_C:-}" ] && PARENT_DARM_OVR=$PARENT_DARM_OVR_C
PARENT_STEP=${PARENT_STEP_C:-200}
[ -s "$TN_PARENT_CK" ] || die "parent checkpoint missing: $TN_PARENT_CK"
dmd_check_inputs || die "missing or wrong inputs"
SRCMD5=$(dmd_srcmd5); say "srcmd5=$SRCMD5"
if [ "$ARGCHECK" != 1 ]; then
  grep -q "srcmd5=$SRCMD5" "$TN_STATE/GATE_PASS" 2>/dev/null || die "no R0 GATE_PASS for this code (srcmd5=$SRCMD5)"
fi

set_run_env() {
  dmd_clean_env
  # Dec-11: bind host memory to the 4 Grace NUMA nodes (GH200 HBM spill fix, see tn_ad_stat_dec10.sbatch); after
  # dmd_clean_env, which unsets ARRWM_SRUN_ARGS.
  export ARRWM_SRUN_ARGS="--mem-bind=mask_mem:0xf" TORCHINDUCTOR_COMPILE_THREADS=1
  export PHASE3_INPLACE_WINDOW=${PHASE3_INPLACE_WINDOW:-480}   # Dec-11 review S2: no 3x retry of deterministic crashes
  export PHASE3_AXIS=no_gan PHASE3_PARENT_JOB="$TN_PARENT_JOB"
  export PHASE3_DARM_OVERRIDE="$ARM_DARM" ODE_CKPT="$DMD_ODE_KL" PHASE3_MAX_REQUEUE=0 PHASE3_EXPECTED_NODES="$TN_NODES"
  if [ -n "$PARENT_DARM_OVR" ]; then export PHASE3_PARENT_DARM_OVERRIDE="$PARENT_DARM_OVR"; fi
  [ "$PARENT_STEP" != 200 ] && export PHASE3_PARENT_STEP_OVERRIDE="$PARENT_STEP"
}
EXPECT=$DEC03_CAMP/expected/last_wins_rolling.txt
[ -s "$EXPECT" ] || die "missing $EXPECT"
LW=$( set_run_env; export PHASE3_PRINT_ONLY=1 PHASE3_EXTRA_OVERRIDES="$EXTRA"
      bash "$WRAP" 2>&1 | grep -a '^\[P3-ROLL-4N\] last_wins=\[' | tail -n 1 )
EXP=$(cat "$EXPECT")
[ "$LW" = "${EXP%\]}$EXTRA]" ] || die "arguments are not the August rolling set plus [$EXTRA]"
PCK=$( set_run_env; export PHASE3_PRINT_ONLY=1; bash "$WRAP" 2>&1 | grep -a -o "/scratch[^ ]*phase1_step$(printf '%07d' $PARENT_STEP).pt" | head -n 1 )
say "argument check passed ($TN_ARM = August rolling recipe + [$EXTRA]); launcher parent=$PCK"
[ -z "$PCK" ] || [ "$PCK" = "$TN_PARENT_CK" ] || die "launcher would resume $PCK, expected $TN_PARENT_CK"
if [ "$ARGCHECK" = 1 ]; then say "argcheck-only: stopping before any GPU work"; exit 0; fi

tn_watch_ckpt "$CK" "$DONE" "$J" &
WATCH=$!
CWATCH=""
# Dec-08: CS4 pairs exist only on steps whose trained chunk starts inside rollout-2's span -> allow 10 CARN rows before
# declaring "not training" (review: 3 rows gave a ~10-20% false-cancel risk).
CARN_ROWS_MAX=3; { [ "$TN_ARM" = CS4 ] || { [ "$TN_ARM" = CG1B ] || [ "$TN_ARM" = CG1A ] || [ "$TN_ARM" = CG1A22 ] || [ "$TN_ARM" = CG1A31 ] || [ "$TN_ARM" = CG1A32 ] || [ "$TN_ARM" = CG1A41 ] || [ "$TN_ARM" = CG1A42 ] || [ "$TN_ARM" = CG1A51 ] || [ "$TN_ARM" = CG1A41C5 ] || [ "$TN_ARM" = CG1A4G ] || [ "$TN_ARM" = CG1A51G2 ] || [ "$TN_ARM" = CG1A51G4 ] || [ "$TN_ARM" = A6SMK ] || [ "$TN_ARM" = A6 ] || [ "$TN_ARM" = A6B ] || [ "$TN_ARM" = CG1A41C4 ] || [ "$TN_ARM" = CG1A41N1 ] || [ "$TN_ARM" = CG1A51N1 ]; }; } && CARN_ROWS_MAX=10
if [ "$TN_ARM" = C ] || [ "$TN_ARM" = CW ] || [ "$TN_ARM" = CNI ] || [ "$TN_ARM" = CWP ] || [ "$TN_ARM" = CWNI ] || [ "$TN_ARM" = CG4 ] || [ "$TN_ARM" = CG2 ] || [ "$TN_ARM" = CS4 ] || { [ "$TN_ARM" = CG1B ] || [ "$TN_ARM" = CG1A ] || [ "$TN_ARM" = CG1A22 ] || [ "$TN_ARM" = CG1A31 ] || [ "$TN_ARM" = CG1A32 ] || [ "$TN_ARM" = CG1A41 ] || [ "$TN_ARM" = CG1A42 ] || [ "$TN_ARM" = CG1A51 ] || [ "$TN_ARM" = CG1A41C5 ] || [ "$TN_ARM" = CG1A4G ] || [ "$TN_ARM" = CG1A51G2 ] || [ "$TN_ARM" = CG1A51G4 ] || [ "$TN_ARM" = A6SMK ] || [ "$TN_ARM" = A6 ] || [ "$TN_ARM" = A6B ] || [ "$TN_ARM" = CG1A41C4 ] || [ "$TN_ARM" = CG1A41N1 ] || [ "$TN_ARM" = CG1A51N1 ]; }; then
  # Dec-06: confirm early that CARN really trains (fn_tf_loss > 0, fn_tf_skipped = 0 in the offline wandb file);
  # if >= 3 logged CARN rows show no training, stop the job instead of spending the full branch.
  ( while sleep 120; do
      wd=$(dmd_wandb_dir_from_log "$LOG"); [ -n "$wd" ] || continue
      out=$("$DMD_PY" "$TN_CAMP/carn_smoke_check.py" "$wd" "$DEC03_CAMP/extract_wandb_history.py" 2>&1 | tail -n 1)
      seen=$(echo "$out" | sed -n 's/.*rows_with_carn_keys=\([0-9]*\).*/\1/p'); ok=$(echo "$out" | sed -n 's/.*rows_trained=\([0-9]*\).*/\1/p')
      if [ "${ok:-0}" -ge 1 ]; then echo "$(date -u +%FT%TZ) job=$J $out" > "$TN_STATE/${TN_ARM}_CARN_TRAINING_OK"; say "CARN training confirmed: $out"; exit 0; fi
      if [ "${seen:-0}" -ge "$CARN_ROWS_MAX" ]; then echo "$(date -u +%FT%TZ) job=$J $out" > "$TN_STATE/${TN_ARM}_CARN_NOT_TRAINING"; say "CARN NOT training ($out); stopping"
        for s in $(squeue -h -s -j "$J" -o '%i' 2>/dev/null | grep -v -E '\.(batch|extern|interactive)$'); do scancel "$s" || true; done; exit 0; fi
    done ) &
  CWATCH=$!
fi
if [ "$TN_ARM" = G2 ] || [ "$TN_ARM" = G3 ] || [ "$TN_ARM" = G3N1 ] || [ "$TN_ARM" = G3C4 ] || [ "$TN_ARM" = G3C5 ] || [ "$TN_ARM" = G3W ] || [ "$TN_ARM" = G3NI ] || [ "$TN_ARM" = G3T2 ] || [ "$TN_ARM" = G3T4 ] || [ "$TN_ARM" = CG4 ] || [ "$TN_ARM" = G3X2 ] || [ "$TN_ARM" = CG2 ] || [ "$TN_ARM" = CS4 ] || { [ "$TN_ARM" = CG1B ] || [ "$TN_ARM" = CG1A ] || [ "$TN_ARM" = CG1A22 ] || [ "$TN_ARM" = CG1A31 ] || [ "$TN_ARM" = CG1A32 ] || [ "$TN_ARM" = CG1A41 ] || [ "$TN_ARM" = CG1A42 ] || [ "$TN_ARM" = CG1A51 ] || [ "$TN_ARM" = CG1A41C5 ] || [ "$TN_ARM" = CG1A4G ] || [ "$TN_ARM" = CG1A51G2 ] || [ "$TN_ARM" = CG1A51G4 ] || [ "$TN_ARM" = A6SMK ] || [ "$TN_ARM" = A6 ] || [ "$TN_ARM" = A6B ] || [ "$TN_ARM" = CG1A41C4 ] || [ "$TN_ARM" = CG1A41N1 ] || [ "$TN_ARM" = CG1A51N1 ]; }; then
  GCK_EXTRA=""; [ "$TN_ARM" = G3NI ] && GCK_EXTRA="--no-project"; { [ "$TN_ARM" = CG4 ] || [ "$TN_ARM" = CG2 ] || [ "$TN_ARM" = CS4 ] || { [ "$TN_ARM" = CG1B ] || [ "$TN_ARM" = CG1A ] || [ "$TN_ARM" = CG1A22 ] || [ "$TN_ARM" = CG1A31 ] || [ "$TN_ARM" = CG1A32 ] || [ "$TN_ARM" = CG1A41 ] || [ "$TN_ARM" = CG1A42 ] || [ "$TN_ARM" = CG1A51 ] || [ "$TN_ARM" = CG1A41C5 ] || [ "$TN_ARM" = CG1A4G ] || [ "$TN_ARM" = CG1A51G2 ] || [ "$TN_ARM" = CG1A51G4 ] || [ "$TN_ARM" = A6SMK ] || [ "$TN_ARM" = A6 ] || [ "$TN_ARM" = A6B ] || [ "$TN_ARM" = CG1A41C4 ] || [ "$TN_ARM" = CG1A41N1 ] || [ "$TN_ARM" = CG1A51N1 ]; }; } && GCK_EXTRA="--allow-carn"
  # Dec-07: confirm the fixed GAN is live (D trains, G-term on with tiles/projection/random chunk) and CARN stays inert.
  # CARN training -> stop at once; no pass by step ~260 (D from 200, G from 220) -> stop.
  ( while sleep 120; do
      wd=$(dmd_wandb_dir_from_log "$LOG"); [ -n "$wd" ] || continue
      out=$("$DMD_PY" "$TN_CAMP/gan_check.py" "$wd" "$DEC03_CAMP/extract_wandb_history.py" $GCK_EXTRA 2>&1); rcg=$?
      last=$(echo "$out" | grep -a 'GAN-CHECK step=' | tail -n 1 | sed -n 's/.*step=\([0-9]*\).*/\1/p')
      if [ $rcg -eq 0 ]; then echo "$(date -u +%FT%TZ) job=$J $(echo "$out" | tail -n 2 | tr '\n' ' ')" > "$TN_STATE/${TN_ARM}_GAN_OK"; say "GAN fix live: $(echo "$out" | tail -n 2 | tr '\n' ' ')"; exit 0; fi
      if [ $rcg -eq 1 ] || [ "${last:-0}" -ge 260 ]; then echo "$(date -u +%FT%TZ) job=$J rc=$rcg last=$last $(echo "$out" | tail -n 3 | tr '\n' ' ')" > "$TN_STATE/${TN_ARM}_GAN_FAILED"
        say "GAN check failed (rc=$rcg last_step=$last); stopping"
        for s in $(squeue -h -s -j "$J" -o '%i' 2>/dev/null | grep -v -E '\.(batch|extern|interactive)$'); do scancel "$s" || true; done; exit 0; fi
    done ) &
  GWATCH=$!
fi
# Dec-10: j9256778 attempt 1 started with ~49 GB of foreign memory on GPU 0 (relaunch 2 min later was clean) and OOM'd.
# (a) wait until every GPU on every node holds < 2 GB before launching (max 10 min, then go anyway and say so);
# (b) log per-process GPU memory every 60 s for the whole job so any recurrence names the process.
GPULOG=$TN_CAMP/logs/${TN_ARM}_gpu_procs_j${J}.log
for _w in $(seq 1 20); do
  _busy=$(srun --overlap --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c 'nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " -v h=$(hostname) "\$2>2048{print h\":gpu\"\$1\"=\"\$2\"MiB\"}"' 2>/dev/null)
  [ -z "$_busy" ] && { say "GPUs clean before launch (check $_w)"; break; }
  say "GPUs not clean before launch (check $_w/20): $_busy"
  srun --overlap --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c 'nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv,noheader; ps -eo pid,user,etime,cmd --sort=-etime | grep -v "^ *[0-9]* root" | head -20' 2>/dev/null | sed "s/^/[gpu-busy] /" | cut -c1-240
  sleep 30
done
( while sleep 60; do
    srun --overlap --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c 'nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader | sed "s/^/$(date -u +%T) $(hostname) /"; nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader | sed "s/^/$(date -u +%T) $(hostname) GPU /"' 2>/dev/null >> "$GPULOG"
  done ) &
GPUWATCH=$!
say "ROLL: resume $TN_PARENT_CK -> $RUN_DIR ; stop at step $TN_STOP_STEP ; nodes $TN_NODES ; log $LOG"
( set_run_env; export PHASE3_EXTRA_OVERRIDES="$EXTRA"; bash "$WRAP" ) 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
sleep 5; kill "$WATCH" 2>/dev/null || true; kill "$GPUWATCH" 2>/dev/null || true; [ -n "$CWATCH" ] && kill "$CWATCH" 2>/dev/null || true; [ -n "${GWATCH:-}" ] && kill "$GWATCH" 2>/dev/null || true
WD=$(dmd_wandb_dir_from_log "$LOG")
[ -n "$WD" ] && "$DMD_PY" "$DEC03_CAMP/extract_wandb_history.py" "$WD" --out "$TN_CAMP/logs/${TN_ARM}_rolling_branch_j${J}_history.tsv" | tail -n 20
if [ -s "$DONE" ]; then say "DONE: $CK"; ls -l "$RUN_DIR"/phase1_step*.pt; exit 0; fi
echo "$(date -u +%FT%TZ) job=$J rc=$rc latest=$(ls "$RUN_DIR"/phase1_step*.pt 2>/dev/null | tail -n 1)" >> "$TN_STATE/${TN_ARM}_ENDED_EARLY"
say "ended before step $TN_STOP_STEP (rc=$rc); recorded as a result"
exit 0
