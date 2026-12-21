#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-bm-b8
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:15:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-17 DEFINITIVE RUN, one 200-step block per job (user: "the no tn but with our new search split neighbour tn added on.
# Run it for 200 steps and monitor it ... If it does equal or better, then run it for another 200 steps and check again.
# Keep doing this until it hits 800 steps or fails ... a training video every 45 steps"; "global batch size 8 job's node
# request 2 - please do not exceed these!"). 2 nodes = global batch 8. = the no-TN run's line (tn_r1d_notn_dec15.sbatch)
# + the block-match TN keys + scene_planned_draws_per_class=512 (same scene mix as the 16-GPU runs).
#   TNBM_W        overall TN strength (from the smoke's gradient telemetry)       -- required
#   TNBM_MAXSTEPS 200 / 400 / 600 / 800: this block's last step                   -- required
#   TNBM_RESUME   1 for blocks 2-4 (auto_resume=true); unset for block 1
# Blocks 2-4 resume: the previous block's step checkpoint is hard-linked into this job's run directory while the job is
# pending, and auto_resume=true picks it up. Guards warn only; every stop is by hand.
export AD_TAG=R1d_TNBM_b8_dec17
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
: "${TNBM_W:?set TNBM_W}" "${TNBM_MAXSTEPS:?set TNBM_MAXSTEPS}"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_bm_keys.sh
export AD_EXTRA_MORE="$NOTN_LINE $TNBM_KEYS"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/speed_dec16.sh
RES=false; [ "${TNBM_RESUME:-0}" = "1" ] && RES=true      # block 1 starts from the ODE init; blocks 2-4 resume
export AD_EXTRA_MORE="$AD_EXTRA_MORE sample_interval=45 sample_7chunk_enabled=true checkpoint_interval=200 auto_resume=$RES max_steps=$TNBM_MAXSTEPS"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
