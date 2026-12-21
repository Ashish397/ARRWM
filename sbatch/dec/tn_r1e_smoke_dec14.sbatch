#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-r1esmk
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 RUN-1e SMOKE (1 node, 40 steps, NO checkpoints). Run 1e = run 1d EXACTLY (restart/03_R1d3_dec13.sh settings: TN 0.1
# mean-normalised, critic 0.3, VGG pixel GAN 0.3 / 5 D steps / delay 0 / ramp 20, scene sampler green 15% urban_other 2%
# indoor excluded) + pixel_gan_cond_enabled=true (context-conditioned D + mismatched-context negatives, weight 1.0;
# user 2026-12-14: "implement it and get it reviewed ... test it with a one node smoke"). Guards WARN ONLY (user: no autostop).
export AD_TAG=R1eSMK
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export AD_EXTRA_MORE="encoded_root=/projects/u6ye/fbots/frodobots_encoded holdout_zarr_list=configs/holdout_rides_run2.txt scene_sampler_enabled=true scene_labels_path=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/scene_labels_frodobots_encoded.json stat_anchor_loss_weight=0.1 stat_anchor_M2_short_weight=1.108 stat_anchor_TV_short_weight=3.548 stat_anchor_M1_short_weight=5.270e-7 stat_anchor_MEAN_short_weight=23.42 pixel_gan_weight=0.3 generator_action_z_guidance_weight=0.3 carn_align_reject=1.0 carn_align_local=true keep_last_n_checkpoints=6 pixel_gan_d_steps=5 pixel_gan_g_ramp=20 sample_interval=15 scene_shares=green:0.15,urban_other:0.02 scene_exclude_extra=indoor scene_max_uses=3 pixel_gan_g_delay=0 pixel_gan_cond_enabled=true pixel_gan_cond_mis_weight=1.0 update_guard_abort=false update_guard_max_resyncs=1000000 gan_grad_telemetry_every=5 max_steps=40 checkpoint_interval=999999 save_final_checkpoint=false"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
