#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-1d-m1
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Guards warn only (update_guard_abort=false, unlimited resyncs); all stops by hand.
# Dec-17 (user: "change the mean only run to a m1 only run, put it on 0.25 as it was before, the M2 and TV and mean you can turn off")
# = run 1d EXACTLY (same overrides as tn_r1d_notn_dec15 / tn_r1d_nocarn_dec15, fresh from the same KL ODE init) + ONLY:
#   TN: M1 only at run 1d's weight 5.270e-7 (= 0.25 per unit, as in 1d), MEAN = M2 = TV = 0, lambda 0.1 as 1d.
#   Copy of tn_r1d_mean05_dec16.sbatch (md5 928772d7); only job name, AD_TAG, these comments and the M1/MEAN weights differ.
#   Speed: speed_dec16.sh (training videos off, single-write checkpoints, max_steps 800); training maths unchanged.
export AD_TAG=R1d_M1_dec17
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export AD_EXTRA_MORE="encoded_root=/projects/u6ye/fbots/frodobots_encoded holdout_zarr_list=configs/holdout_rides_run2.txt scene_sampler_enabled=true scene_labels_path=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/scene_labels_frodobots_encoded.json stat_anchor_loss_weight=0.1 stat_anchor_M2_short_weight=0.0 stat_anchor_TV_short_weight=0.0 stat_anchor_M1_short_weight=5.270e-7 stat_anchor_MEAN_short_weight=0.0 pixel_gan_weight=0.3 generator_action_z_guidance_weight=0.3 carn_align_reject=1.0 carn_align_local=true keep_last_n_checkpoints=6 pixel_gan_d_steps=5 pixel_gan_g_ramp=20 sample_interval=15  scene_shares=green:0.15,urban_other:0.02 scene_exclude_extra=indoor scene_max_uses=3 pixel_gan_g_delay=0 update_guard_abort=false update_guard_max_resyncs=1000000"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/speed_dec16.sh
# Dec-17 user: "JUST MAKE IT OUTPUT THE TRAINING VIDEOS EVERY 50 STEPS THEN AS WE DID BEFORE EVERY 15 STEPS" -> training videos back on
# (last dotlist key wins over speed_dec16.sh): sample_interval=50 + the 7-chunk rollout that goes with each video.
export AD_EXTRA_MORE="$AD_EXTRA_MORE sample_interval=50 sample_7chunk_enabled=true"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
