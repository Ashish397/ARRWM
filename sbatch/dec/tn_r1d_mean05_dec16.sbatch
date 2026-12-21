#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-1d-mean05
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Guards warn only (update_guard_abort=false, unlimited resyncs); all stops by hand.
# Dec-16 (user: "ok just run 1d with 0.5 on mean, 0 on m1, m2, tv please. Run it on the quickest matched version.")
# = run 1d EXACTLY (same overrides as tn_r1d_notn_dec15 / tn_r1d_nocarn_dec15, fresh from the same KL ODE init) + ONLY:
#   TN: MEAN 0.5 per unit of real-footage drift = 0.5/0.0106734 = 46.84 (2x run 1d's 23.42), M1 = M2 = TV = 0, lambda 0.1 as 1d.
#   Speed: speed_dec16.sh (training videos off, single-write checkpoints, max_steps 800); training maths unchanged.
export AD_TAG=R1d_MEAN05_dec16
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export AD_EXTRA_MORE="encoded_root=/projects/u6ye/fbots/frodobots_encoded holdout_zarr_list=configs/holdout_rides_run2.txt scene_sampler_enabled=true scene_labels_path=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/scene_labels_frodobots_encoded.json stat_anchor_loss_weight=0.1 stat_anchor_M2_short_weight=0.0 stat_anchor_TV_short_weight=0.0 stat_anchor_M1_short_weight=0.0 stat_anchor_MEAN_short_weight=46.84 pixel_gan_weight=0.3 generator_action_z_guidance_weight=0.3 carn_align_reject=1.0 carn_align_local=true keep_last_n_checkpoints=6 pixel_gan_d_steps=5 pixel_gan_g_ramp=20 sample_interval=15  scene_shares=green:0.15,urban_other:0.02 scene_exclude_extra=indoor scene_max_uses=3 pixel_gan_g_delay=0 update_guard_abort=false update_guard_max_resyncs=1000000"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/speed_dec16.sh
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
