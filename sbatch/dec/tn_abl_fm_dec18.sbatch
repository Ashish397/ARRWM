#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=abl-fm
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=05:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 ICML ABLATION SET for the flagship (frame-match TN run j9578458, tn_fm_run_dec18.sbatch).
# User 2026-12-18: "40 hours means 4 jobs", "we run them all up to 800 steps", "Save checkpoints every 200 and make
# sure you clear the old checkpoints when the new checkpoints come in", "you can reduce the training videos".
# Each job = the flagship launcher EXACTLY (same keys, same order, 2 nodes = global batch 8, fresh from the ODE init,
# 800 steps) + ONE change, chosen by ABL:
#   notn    TN off: stat_anchor_loss_weight=0.0 (every other key, incl. the online critic, unchanged)
#   nocarn  CARN off in the rollout (the Dec-15 no-CARN keys); the TN is unchanged (it calls the matcher itself)
#   mseode  generator init = MSE ODE (run3_flip2_roll10k step 400) instead of the KL ODE; CARN and TN on
#   gauss   i.i.d. Gaussian in place of CARN's F output, size-matched per row (the Dec-15 Gaussian keys)
# Differences from the flagship launcher that are NOT the ablation (none changes the training maths):
#   sample_interval=200 (flagship 45): 3 training videos per run (steps 200/400/600) instead of 17
#   keep_last_n_checkpoints=2 (flagship 6): steps 600 and 800 remain at the end
#   after training: bf16 inference copies (.lean.pt, ~3 GB) of steps 800 and 600 for the eval on the local machine
# Guards warn only (update_guard_abort=false in NOTN_LINE); every stop is by hand. max_steps is LAST in the line.
#   submit:  sbatch --job-name=abl-notn --export=ALL,ABL=notn tn_abl_fm_dec18.sbatch     (needs the user's go)
set -uo pipefail
ABL=${ABL:?set ABL=notn|nocarn|mseode|gauss|mseode_nocarn}
# sbatch --export=ALL carries the login shell's variables: clear the two that would silently change a run.
unset AD_SMOKE_STEPS AD_ODE_CKPT
case "$ABL" in
  notn)   ABL_KEYS="stat_anchor_loss_weight=0.0" ;;
  nocarn) ABL_KEYS="forward_noiser_enabled=false forward_noiser_cycle_enabled=false reverse_noiser_dedrift_enabled=false reverse_noiser_dedrift_apply_to_commit=false" ;;
  mseode) ABL_KEYS=""
          export AD_ODE_CKPT=/scratch/u6ye/as1748.u6ye/ARRWM/logs/ode14e_pilot/run3_flip2_roll10k/action_ode_step0000400.pt
          [ -s "$AD_ODE_CKPT" ] || { echo "[ABL] missing $AD_ODE_CKPT"; exit 2; } ;;
  gauss)  ABL_KEYS="carn_fnoise_kind=gauss carn_fnoise_gauss_rel=-1" ;;
  mseode_nocarn)   # Dec-19: MSE ODE init AND CARN off (TN on). Pairs with the finished nocarn run (KL ODE, CARN off, TN on).
          ABL_KEYS="forward_noiser_enabled=false forward_noiser_cycle_enabled=false reverse_noiser_dedrift_enabled=false reverse_noiser_dedrift_apply_to_commit=false"
          export AD_ODE_CKPT=/scratch/u6ye/as1748.u6ye/ARRWM/logs/ode14e_pilot/run3_flip2_roll10k/action_ode_step0000400.pt
          [ -s "$AD_ODE_CKPT" ] || { echo "[ABL] missing $AD_ODE_CKPT"; exit 2; } ;;
  *) echo "[ABL] unknown ABL=$ABL"; exit 2 ;;
esac
TAGU=$(echo "$ABL" | tr a-z A-Z)
# Dec-19 (user: "run plan 2" = MSE ODE on ONE node, global batch 4, checkpoints every 100, keep all): the node count comes
# from `sbatch --nodes=1` (the run script reads SLURM_NNODES; one sample per GPU, so 1 node = batch 4). ABL_BTAG names the
# batch in the run tag so a batch-4 run is never filed as b8. No training key changes with the node count.
export AD_TAG=FMabl_${TAGU}_${ABL_BTAG:-b8}_dec18
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export TNBM_W=50
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_bm2_keys.sh
export AD_EXTRA_MORE="$NOTN_LINE $TNBM2_KEYS"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/speed_dec16.sh
# Dec-19 (user: "take out all the training videos from the mse ode"): ABL_NOVID=1 turns the training videos off with the
# speed_dec16.sh keys (sample_interval=0 sample_7chunk_enabled=false). Default (unset) is unchanged: 3 videos, as the
# no-TN / no-CARN / Gaussian runs of Dec-18 used.
VID_KEYS="sample_interval=200 sample_7chunk_enabled=true"
[ "${ABL_NOVID:-0}" = "1" ] && VID_KEYS="sample_interval=0 sample_7chunk_enabled=false"
# Dec-19 (user: step the time limit down until the job starts): run length and checkpoint cadence can be set per
# submission so a shorter limit ends cleanly at a checkpoint. No schedule reads max_steps (the trainer only loops to it),
# so a run to step N equals the first N steps of the 800-step run. Defaults = the Dec-18 runs (800 / 200 / keep 2).
MAXS=${ABL_MAXSTEPS:-800}; CKE=${ABL_CKPT_EVERY:-200}; KEEP=${ABL_KEEP:-2}
export AD_EXTRA_MORE="$AD_EXTRA_MORE $VID_KEYS gan_grad_telemetry_every=25 checkpoint_interval=$CKE keep_last_n_checkpoints=$KEEP auto_resume=false $ABL_KEYS max_steps=$MAXS"
echo "[ABL $(date -u +%FT%TZ) j$SLURM_JOB_ID] ABL=$ABL tag=$AD_TAG ode=${AD_ODE_CKPT:-KL default} keys: $ABL_KEYS videos: $VID_KEYS max_steps=$MAXS ckpt_every=$CKE keep=$KEEP"
bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
rc=$?
echo "[ABL $(date -u +%FT%TZ) j$SLURM_JOB_ID] training rc=$rc"
# Inference copies for the local eval. Training is finished here, so a failure below loses nothing.
NN=${SLURM_NNODES:-2}   # the run script names the folder by node count
R=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_${NN}n_${AD_TAG}/dmd10k_phase3_pureroll_asdesigned_dec11_${NN}n_${AD_TAG}_j${SLURM_JOB_ID}
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
NUMA=""; command -v numactl >/dev/null 2>&1 && NUMA="numactl --membind=0-3"
for CK in $(ls -r $R/phase1_step*.pt 2>/dev/null | grep -v "\.lean\.pt$"); do
  if [ -s "$CK" ]; then
    PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM $NUMA $PY -c "import sys; from interactive.engine import save_lean_checkpoint; print(save_lean_checkpoint(sys.argv[1]))" "$CK" 2>&1 | tail -1
    ls -la "$CK.lean.pt" 2>&1 | cut -c1-200
  else
    echo "[ABL] no $CK"
  fi
done
echo "[ABL $(date -u +%FT%TZ) j$SLURM_JOB_ID] done rc=$rc"
exit $rc
