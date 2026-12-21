#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-run1f-res
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# RESUME after NODE_FAIL of j9411221 at step 119 (step-100 checkpoint hard-linked into this job dir). Dec-14 RUN 1f (user: "implement it and send another training run please. It should have run 1d base. If by step 600 it
# has not outdone run 1d then do not bother continuing it. Also check it at step 400."). = run 1d EXACTLY
# (tn_run1d3_dec13.cmd.sh overrides, fresh from the same init) + 3 real seed chunks pinned in training: sink 9 frames +
# 21 recent (span 30), KV buffer 54 (= tested inference layout, fixed 24-frame sink gap). Guards warn only (user: no
# autostop): update_guard_abort=false, unlimited resyncs. Stops are done by hand (step-400 check, step-600 decision).
export AD_TAG=R1f_dec14
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
export AD_EXTRA_MORE="encoded_root=/projects/u6ye/fbots/frodobots_encoded holdout_zarr_list=configs/holdout_rides_run2.txt scene_sampler_enabled=true scene_labels_path=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/scene_labels_frodobots_encoded.json stat_anchor_loss_weight=0.1 stat_anchor_M2_short_weight=1.108 stat_anchor_TV_short_weight=3.548 stat_anchor_M1_short_weight=5.270e-7 stat_anchor_MEAN_short_weight=23.42 pixel_gan_weight=0.3 generator_action_z_guidance_weight=0.3 carn_align_reject=1.0 carn_align_local=true keep_last_n_checkpoints=6 pixel_gan_d_steps=5 pixel_gan_g_ramp=20 sample_interval=15  scene_shares=green:0.15,urban_other:0.02 scene_exclude_extra=indoor scene_max_uses=3 pixel_gan_g_delay=0 local_attn_size_schedule=[[0,30]] model_kwargs.local_attn_size=30 model_kwargs.sink_size=9 kv_cache_extra_frames=12 auto_resume=true update_guard_abort=false update_guard_max_resyncs=1000000"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
