#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-bm2-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-18 SMOKE of the Dec-18 recipe (user: "Test it on the node to check how much longer the gan stuff takes"; "make sure
# the smoke only lasts for half an hour or less"; "global batch size 8 job's node request 2 - please do not exceed these").
# ONE node (user 2026-12-18: "smokes are only ever one node and for half an hour max") = 4 ranks, global batch 4;
# HARD 30-min Slurm limit; 51 outer steps = 11 generator iterations. From the ODE init, like block 1 of the run.
# Measures: GAN decode / D-update time and memory with 2 extra chunks; critic teacher decode + tracker time, the tracker's
# reading against the true code, critic loss before each update, critic_trained on pass-1 iterations only; TN tracking
# ([tn-trk]) and the gradient shares per term (telemetry every generator step); 2 decoded pass-1 clips from rank 0.
# max_steps is LAST in the line.
export AD_TAG=TNBM2_SMK_dec18
export AD_SMOKE_STEPS=51
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export TNBM_W=50
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_bm2_keys.sh
export AD_EXTRA_MORE="$NOTN_LINE $TNBM2_KEYS action_teacher_dump_clips=2 checkpoint_single_write=true gan_grad_telemetry_every=5 sample_interval=0 sample_7chunk_enabled=false checkpoint_interval=999999 max_steps=51"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
