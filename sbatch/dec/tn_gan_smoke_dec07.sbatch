#!/bin/bash
# Dec-07 one-node GAN-fix smoke: rolling paper recipe + the G2 GAN-fix flags (TN_G2_SMOKE_EXTRA: D from step 0, G-term
# from step 2), launcher's own PHASE3_SMOKE path (few steps, no checkpoint), offline wandb ON so gan_check.py can read it.
# Pass = launcher rc 0, step lines, and gan_check.py --final PASS (D trains, fixed G-term live, CARN inert).
# Exit 1 on failure: G2 is chained afterok and is then cancelled.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-gan-smoke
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
say() { echo "[TN-GAN-SMOKE $(date -u +%FT%TZ) j$J] $*"; }
dmd_check_inputs || { say "missing or wrong inputs"; exit 1; }
say "srcmd5=$(dmd_srcmd5)"
grep -q "pix_fake_select_mode" trainer/causal_action_forcing_train.py && grep -q "dcstd_grad_hp" model/ladd_pixel_features.py || { say "code has no GAN fix"; exit 1; }
say "ladd_pixel_features md5=$(md5sum model/ladd_pixel_features.py | cut -c1-32)"
_EV=TN_${GAN_SMOKE_ARM:-G2}_SMOKE_EXTRA; SMOKE_EXTRA=${!_EV:-}
[ -n "$SMOKE_EXTRA" ] || { say "no $_EV in tn_explore_env.sh"; exit 1; }
say "arm=${GAN_SMOKE_ARM:-G2} extra=[$SMOKE_EXTRA]"
log=$TN_CAMP/logs/smoke_ganfix_j${J}.log
( dmd_clean_env
  export PHASE3_AXIS=no_gan PHASE3_SMOKE=1 PHASE3_SMOKE_MAX_STEPS=${GAN_SMOKE_STEPS:-6} PHASE3_SMOKE_DISABLE_WANDB=false
  export PHASE3_EXPECTED_NODES=1 PHASE3_MAX_INPLACE_ATTEMPTS=2 PHASE3_MAX_REQUEUE=0
  export PHASE3_DARM_OVERRIDE="phase3_rolling_smoke_1n_no_gan_ganfix_${GAN_SMOKE_ARM:-G2}_dec07"
  export ODE_CKPT="$DMD_ODE_KL" PHASE3_EXTRA_OVERRIDES="$SMOKE_EXTRA"
  bash sbatch/dec/run_phase3_rolling_definitive_4node.sbatch ) 2>&1 | tee -a "$log"
rc=${PIPESTATUS[0]}
n=$(grep -a -c -E '(\[rank 0\] INFO |INFO:root:)\[ActionForcing\] step=' "$log" || true)
WD=$(dmd_wandb_dir_from_log "$log")
say "launcher rc=$rc step_lines=$n wandb=$WD"
say "pixel feature source: $(grep -a -o 'LaddPixelFeatureSource(source=[^)]*)' "$log" | head -n 1)"
if [ -n "${GAN_SMOKE_REQUIRE:-}" ] && ! grep -a -q -- "$GAN_SMOKE_REQUIRE" "$log"; then say "required build string '$GAN_SMOKE_REQUIRE' not in log"; n=0; fi
cc=1
[ -n "$WD" ] && { "$DMD_PY" "$TN_CAMP/gan_check.py" "$WD" "$DEC03_CAMP/extract_wandb_history.py" --final ${GAN_SMOKE_CHECK_FLAGS:-} | tail -n 20; cc=${PIPESTATUS[0]}; }
if [ "${GAN_SMOKE_CARN:-0}" = 1 ]; then   # Dec-08: CARN arms must also show CARN actually training
  [ -n "$WD" ] && { "$DMD_PY" "$TN_CAMP/carn_smoke_check.py" "$WD" "$DEC03_CAMP/extract_wandb_history.py" | tail -n 8; c2=${PIPESTATUS[0]}; } || c2=1
  grep -a -E "CARN-DEDRIFT|\[FN-|StatsCARN|ReverseNoiser|reverse_noiser" "$log" | head -n 12
  [ "${c2:-1}" -eq 0 ] || { say "CARN not training in smoke"; cc=1; }
fi
dmd_drain_gpus >/dev/null 2>&1 || true
if [ "$rc" -eq 0 ] && [ "$n" -ge 1 ] && [ "$cc" -eq 0 ]; then
  echo "$(date -u +%FT%TZ) job=$J ganfix step_lines=$n" >> "$TN_STATE/GAN_SMOKE_OK"; say "GAN SMOKE OK"; exit 0
fi
grep -a -E 'Error|Traceback' "$log" | tail -n 12
echo "$(date -u +%FT%TZ) job=$J rc=$rc steps=$n check=$cc" >> "$TN_STATE/GAN_SMOKE_FAILED"
say "GAN SMOKE FAILED: G2 will be cancelled by the dependency"; exit 1
