#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-r2smk
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-12 run-2 SMOKE (1 node, user asked): run 1's exact args (pure rolling from the KL ODE init) + the agreed run-2 switches:
#   wider data (frodobots_encoded, eval rides held out), scene weighting (inverse frequency, no repeats, no night),
#   TN 0.1, GAN 0.005, critic 1.0 (pending user), F pair guard off (reject 99), option A per-tile alignment, flash off
#   (launcher). First launch on frodobots_encoded scans the rides (~30 min) and caches the manifest in the run's log_dir.
# Checks: starts (flash check, scene census), step time / memory, per-step scene mix, local-alignment stats, term
# gradient ratios (telemetry every 5), no NaN, sample video.
export AD_TAG=R2SMK
export AD_MANIFEST_PICKLE=/nonexistent/force_scan.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export AD_EXTRA_MORE="encoded_root=/projects/u6ye/fbots/frodobots_encoded holdout_zarr_list=configs/holdout_rides_plus_panel32.txt scene_sampler_enabled=true scene_labels_path=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/scene_labels_frodobots_encoded.json stat_anchor_loss_weight=0.1 pixel_gan_weight=0.005 generator_action_z_guidance_weight=1.0 carn_align_reject=99 carn_align_local=true max_steps=40 checkpoint_interval=999999 sample_interval=20 gan_grad_telemetry_every=5 update_guard_max_resyncs=50"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
