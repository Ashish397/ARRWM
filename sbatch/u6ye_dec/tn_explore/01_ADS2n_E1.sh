# NEED=120
# 2-node as-designed stationary 0->200 (gbs 8), bigger pixel GAN. E1: GAN fully off steps 0-19 (timing baseline),
# then D + G term from step 20 with an EXTREME cosine ramp over 20 steps; GAN share telemetry every 10 steps.
cd /scratch/u6ye/as1748.u6ye/ARRWM
export AD_TAG=2n_E1 AD_EXTRA_MORE="pixel_gan_start_step=20 pixel_gan_g_delay=0 pixel_gan_g_ramp=20 gan_grad_telemetry_every=10"
bash sbatch/dec/tn_ad_stat_dec10.sbatch
