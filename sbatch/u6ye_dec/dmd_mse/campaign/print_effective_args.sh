#!/bin/bash
# Login-node dry run: print, one per line, the exact arguments a phase would
# pass to the trainer. Uses the launcher's own PHASE3_PRINT_ONLY=1 output for
# the last-wins block and the base launcher's own text for the rest.
# Starts no job and writes nothing except a temp file in /tmp.
#   print_effective_args.sh stationary|gate|rolling [job-id-placeholder] [parent-job-placeholder]
set -euo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/dmd_mse_env.sh
cd "$DMD_CODE"
phase=${1:?stationary|gate|rolling}; J=${2:-JOBID}; PJ=${3:-PARENTJOB}
EXTRA=""; CKPT=""
case "$phase" in
  stationary) WRAP=sbatch/dec/run_phase3_stationary_definitive_8node.sbatch; TAG=P3-8N; D=$DMD_STAT_DARM; ODE=$DMD_ODE_MSE; MAX=200 ;;
  gate)       WRAP=sbatch/dec/run_phase3_stationary_definitive_8node.sbatch; TAG=P3-8N; D=$DMD_GATE_DARM; ODE=$DMD_ODE_KL; MAX=200
              EXTRA="max_steps=22 checkpoint_interval=999999 save_full_checkpoint=false" ;;
  rolling)    WRAP=sbatch/dec/run_phase3_rolling_definitive_4node.sbatch; TAG=P3-ROLL-4N; D=$DMD_ROLL_DARM; ODE=$DMD_ODE_MSE; MAX=5000; CKPT=200 ;;
  *) echo "unknown phase $phase" >&2; exit 2 ;;
esac
PRINTED=$( dmd_clean_env
  export PHASE3_PRINT_ONLY=1 PHASE3_AXIS=no_gan PHASE3_DARM_OVERRIDE="$D" ODE_CKPT="$ODE"
  [ -n "$EXTRA" ] && export PHASE3_EXTRA_OVERRIDES="$EXTRA"
  if [ "$phase" = rolling ]; then export PHASE3_PARENT_JOB="$PJ" PHASE3_PARENT_DARM_OVERRIDE="$DMD_STAT_DARM"; fi
  bash "$WRAP" 2>&1 )
printf '%s\n' "$PRINTED" | grep -a "^\[$TAG\]" | grep -v 'last_wins=' | sed 's/^/# /' >&2
LW=$(printf '%s\n' "$PRINTED" | grep -a "^\[$TAG\] last_wins=\[" | tail -n 1)
[ -n "$LW" ] || { echo "no last_wins line; launcher output was:" >&2; printf '%s\n' "$PRINTED" >&2; exit 1; }
if [ "${PRINT_LAST_WINS_LINE:-0}" = 1 ]; then printf '%s\n' "$LW"; exit 0; fi
LWBODY=${LW#*last_wins=\[}; LWBODY=${LWBODY%\]}
( dmd_clean_env
  DARM=$D; MAXSTEPS=$MAX; ODE_CKPT=$ODE; COMMITDEDRIFT=true; SLURM_JOB_ID=$J
  [ -n "$CKPT" ] && CKPT_EVERY=$CKPT
  eval "$(grep -E '^(CONFIG|WANDB_SAVE_DIR|LOGDIR|DEXTRA)=' sbatch/dec/carncommit_long.sbatch)"
  body=$(awk '/^  --config \$CONFIG/{f=1} f{print} /run_name=dmd10k_/{exit}' sbatch/dec/carncommit_long.sbatch \
         | sed 's/\\$//' | awk -v c="$LWBODY" '/run_name=dmd10k_/{print c} {print}' | tr '\n' ' ')
  eval "set -- $body"; printf '%s\n' "$@" )
grep -E '^export ' sbatch/dec/carncommit_long.sbatch | sed 's/^/# env: /' >&2
