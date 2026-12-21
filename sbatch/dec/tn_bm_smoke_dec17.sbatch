#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-bm-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-17 SMOKE of the block-match TN (user: "You can smoke this for up to half an hour"; "make sure the smoke only lasts
# for half an hour or less"). 1 node, HARD 30-min Slurm limit, 21 outer steps = 5 generator steps (1, 6, 11, 16, 21),
# one training video at step 16. = the no-TN run's line + the block-match keys. Measures: the TN runs on every rank
# (matched share, no exceptions), its gradient against pure DMD and the GAN at the generated chunk (telemetry every
# generator step), memory, step time. max_steps is LAST in the line (the Dec-17 lesson: an earlier max_steps in the
# extras overrides AD_SMOKE_STEPS).
export AD_TAG=TNBM_SMK_dec17
export AD_SMOKE_STEPS=21
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export TNBM_W=${TNBM_W:-1.0}
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_bm_keys.sh
export AD_EXTRA_MORE="$NOTN_LINE $TNBM_KEYS checkpoint_single_write=true gan_grad_telemetry_every=5 sample_interval=15 sample_7chunk_enabled=true checkpoint_interval=999999 max_steps=21"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
