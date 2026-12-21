#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-run4
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# SUBMITTED with the user's explicit go 2026-12-13 ("Submit run 4 with these params"), queued afterok on the final smoke. Dec-13 RUN 4 = run 3 with (user 2026-12-13): FIXED GAN weight (user: "a fixed weight is enough"; adaptive code stays off); TN 0.1, critic 0.3, GAN 0.01, DMD 1 (user go 2026-12-13); DINO-only pixel GAN (no VGG), RpGAN + R1/R2 gamma 3, weight 1.0, 1 D step/G step at 2e-4 on all decoded frames, D grad clip 1.0, G delay 50 + ramp 20; scene-first sampler green 15%, urban_other 2%, indoor excluded, <=3 uses per window. Run 3 base: run 2 + DINOv2 ViT-S/14 pixel-GAN branch (hinge, weight 0.2 on top of VGG RpGAN; smoke j9320872), samples every 15, guard resyncs 50. Base: RUN 2 (user explicit go 2026-12-12 ~21:00): run 1's exact recipe (tn_ad_proll_dec11.sbatch, pure rolling from the
# KL ODE init, TN_ADP_EXTRA) + the agreed switches:
#   wider data frodobots_encoded (3988-36 training rides), held out: 20 holdout + 8 panel32 FrodoBots + 36 random
#   scene-stratified eval rides (configs/holdout_rides_run2.txt); scene weighting (inverse frequency, no repeats, night and
#   unlabelled excluded); TN 0.1; GAN 0.003; critic 0.3; F pair guard 1.0; option A per-tile alignment; flash off (launcher);
#   checkpoints every 100, keep 6. Ride manifest reused from the smoke (j9313280).
export AD_TAG=R4_dec13
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export AD_EXTRA_MORE="encoded_root=/projects/u6ye/fbots/frodobots_encoded holdout_zarr_list=configs/holdout_rides_run2.txt scene_sampler_enabled=true scene_labels_path=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/scene_labels_frodobots_encoded.json stat_anchor_loss_weight=0.1 pixel_gan_weight=0.01 generator_action_z_guidance_weight=0.3 carn_align_reject=1.0 carn_align_local=true keep_last_n_checkpoints=6 pixel_gan_dino_enabled=true pixel_gan_vgg_enabled=false pixel_gan_dino_weight=1.0 pixel_gan_d_steps=1 pixel_gan_d_clip=1.0 pixel_gan_g_ramp=20 sample_interval=15 update_guard_max_resyncs=50 scene_shares=green:0.15,urban_other:0.02 scene_exclude_extra=indoor scene_max_uses=3 pixel_gan_g_delay=50"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
