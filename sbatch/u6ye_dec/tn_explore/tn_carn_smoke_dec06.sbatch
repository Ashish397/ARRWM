#!/bin/bash
# Dec-06 one-node CARN-fix smoke (user-approved 2026-12-06): rolling paper recipe (GAN off) +
# carn_standalone_projector=true, launcher's own PHASE3_SMOKE path (few steps, no checkpoint).
# Pass = launcher rc 0, step lines, the [CARN-PROJ] build line, and CARN actually training
# (fn_tf_loss > 0 with fn_tf_skipped = 0, read from the offline wandb file by carn_smoke_check.py).
# Exit 1 on failure: CARN-A is chained afterok and is then cancelled.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-carn-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out

set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_explore_env.sh
cd "$DMD_CODE"
mkdir -p "$TN_CAMP/logs" "$TN_STATE"
J=$SLURM_JOB_ID
say() { echo "[TN-CARN-SMOKE $(date -u +%FT%TZ) j$J] $*"; }
dmd_check_inputs || { say "missing or wrong inputs"; exit 1; }
say "srcmd5=$(dmd_srcmd5)"
grep -q "carn_standalone_projector" trainer/causal_action_forcing_train.py || { say "trainer has no CARN fix"; exit 1; }
log=$TN_CAMP/logs/smoke_carnfix_j${J}.log
( dmd_clean_env
  export PHASE3_AXIS=no_gan PHASE3_SMOKE=1 PHASE3_SMOKE_MAX_STEPS=6
  export PHASE3_EXPECTED_NODES=1 PHASE3_MAX_INPLACE_ATTEMPTS=2 PHASE3_MAX_REQUEUE=0
  export PHASE3_DARM_OVERRIDE="phase3_rolling_smoke_1n_no_gan_carnfix_dec06"
  export ODE_CKPT="$DMD_ODE_KL" PHASE3_EXTRA_OVERRIDES="$TN_C_EXTRA"
  bash sbatch/dec/run_phase3_rolling_definitive_4node.sbatch ) 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}
n=$(grep -a -c '\[rank 0\] INFO \[ActionForcing\] step=' "$log" || true)
proj=$(grep -a -c '\[CARN-PROJ\] standalone frozen-teacher projector built' "$log" || true)
WD=$(dmd_wandb_dir_from_log "$log")
say "launcher rc=$rc step_lines=$n carn_proj_lines=$proj wandb=$WD"
cc=1
[ -n "$WD" ] && { "$DMD_PY" "$TN_CAMP/carn_smoke_check.py" "$WD" "$DEC03_CAMP/extract_wandb_history.py" | tail -n 20; cc=${PIPESTATUS[0]}; }
dmd_drain_gpus >/dev/null 2>&1 || true
if [ "$rc" -eq 0 ] && [ "$n" -ge 1 ] && [ "$proj" -ge 1 ] && [ "$cc" -eq 0 ]; then
  echo "$(date -u +%FT%TZ) job=$J carnfix step_lines=$n" >> "$TN_STATE/CARN_SMOKE_OK"; say "CARN SMOKE OK"; exit 0
fi
grep -a -E 'Error|Traceback' "$log" | tail -n 12
echo "$(date -u +%FT%TZ) job=$J rc=$rc steps=$n proj=$proj check=$cc" >> "$TN_STATE/CARN_SMOKE_FAILED"
say "CARN SMOKE FAILED: CARN-A will be cancelled by the dependency"; exit 1
