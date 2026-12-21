#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-ctrl-b8
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 RUN (user: "run it to 800 steps but every 200 steps schedule an eval so we can monitor it. I think there is
# significant startup and close down time so I do not want to add that"): ONE continuous job to step 800 from the ODE
# init, 2 nodes = global batch 8, a checkpoint every 200 steps (the evals are separate jobs on those checkpoints while
# this one keeps training). Guards warn only; every stop is by hand. Training sample videos every 45 steps
# (user 2026-12-18: "when you start get training videos at 45"; set after speed_dec16.sh, which turns them off).
# max_steps is LAST in the line.
# 2026-12-18 CONTROL (tn_ctrl_keys.sh): 200 steps only, judged on the step-45/90 training videos; stopped by hand if it fails.
export AD_TAG=R1d_CTRL_b8_dec18
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export TNBM_W=50
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ctrl_keys.sh
export AD_EXTRA_MORE="$NOTN_LINE $TNCTRL_KEYS"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/speed_dec16.sh
export AD_EXTRA_MORE="$AD_EXTRA_MORE sample_interval=45 sample_7chunk_enabled=true gan_grad_telemetry_every=25 checkpoint_interval=200 keep_last_n_checkpoints=6 auto_resume=false max_steps=200"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
