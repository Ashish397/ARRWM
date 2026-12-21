#!/bin/bash
# NEED=300
# RUN 1d (user 2026-12-13: "Make them 1.0 then and restart, but do it on the same nodes do not cancel them", "Name this
# run 1d", "make the weights so that reviewers don't accuse us of hand tuning"). = RUN 1c exactly, except TN normalised:
# TN = mean over {M2, TV, M1, MEAN} of mse_X / s_X, s_X = real video's own residual vs its matched window (d=0), measured
# on 48 frodobots_encoded TRAINING rides, held-out eval rides excluded (user: "get rid of the leak";
# analysis/stat_anchor_weights/stat_anchor_weights_frodobots_encoded_trainonly_dec13.json):
# s = M2 0.225557, TV 0.0704636, M1 474349, MEAN 0.0106734 -> per-term weight 0.25/s_X; overall lambda 0.1 (user 2026-12-13 ~22:20: "Restart at 0.1" = run 1 TN strength, balanced).
# vs run 1 (TN 1.0 old balance): M2 x1.11, M1 x0.88, MEAN x2.6, TV x3.5; vs 1c x10 more. Runs inside run 1c's allocation j9353519 (holder handoff).
export AD_TAG=R1d3_dec13
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export AD_EXTRA_MORE="encoded_root=/projects/u6ye/fbots/frodobots_encoded holdout_zarr_list=configs/holdout_rides_run2.txt scene_sampler_enabled=true scene_labels_path=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/scene_labels_frodobots_encoded.json stat_anchor_loss_weight=0.1 stat_anchor_M2_short_weight=1.108 stat_anchor_TV_short_weight=3.548 stat_anchor_M1_short_weight=5.270e-7 stat_anchor_MEAN_short_weight=23.42 pixel_gan_weight=0.3 generator_action_z_guidance_weight=0.3 carn_align_reject=1.0 carn_align_local=true keep_last_n_checkpoints=6 pixel_gan_d_steps=5 pixel_gan_g_ramp=20 sample_interval=15 update_guard_max_resyncs=50 scene_shares=green:0.15,urban_other:0.02 scene_exclude_extra=indoor scene_max_uses=3 pixel_gan_g_delay=0"
bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
