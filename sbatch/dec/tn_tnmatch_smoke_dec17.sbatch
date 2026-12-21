#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-match-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-17 PRE-LAUNCH SMOKE (signed spec meanrev/final_spec.md v2 bullet 15, user: "Run your cpu tests and the 1 node smoke"):
# 1 node, 1 generator step. Confirms the committed/train_chunk alignment and that the gt_window_match TN runs end to end.
# = the run config it precedes: tn_r1d_meanm1_dec17.sbatch (run 1d overrides, fresh from the KL ODE init) with ONLY the TN changed:
#   stat_anchor_mode=gt_window_match (+-2 s best match, top-3, w_t from calib_tn_match_dec17.json),
#   MEAN 9.368 (0.1 per unit) + STDC 11.601 (spec bullet 9 rule, calib_tn_match_dec17.json), short horizon only;
#   every other stat weight 0 at BOTH horizons, set explicitly (code defaults for STD/M2/TV are 0.1).
export AD_TAG=TNMATCH_SMK_dec17
export AD_SMOKE_STEPS=1
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
TNKEYS="stat_anchor_loss_weight=0.1 stat_anchor_mode=gt_window_match stat_anchor_match_window_sec=2.0 stat_anchor_match_topk=3 stat_anchor_match_time_weight=0.05803 stat_anchor_rel_tol_short=0.0 stat_anchor_rel_tol_long=0.0 stat_anchor_MEAN_short_weight=9.368 stat_anchor_MEAN_long_weight=0.0 stat_anchor_STDC_short_weight=11.601 stat_anchor_STDC_long_weight=0.0 stat_anchor_M1_short_weight=0.0 stat_anchor_M1_long_weight=0.0 stat_anchor_M2_short_weight=0.0 stat_anchor_M2_long_weight=0.0 stat_anchor_TV_short_weight=0.0 stat_anchor_TV_long_weight=0.0 stat_anchor_STD_short_weight=0.0 stat_anchor_STD_long_weight=0.0 stat_anchor_SOS_short_weight=0.0 stat_anchor_SOS_long_weight=0.0 dmd_42f_clean_match_enabled=false"
export AD_EXTRA_MORE="encoded_root=/projects/u6ye/fbots/frodobots_encoded holdout_zarr_list=configs/holdout_rides_run2.txt scene_sampler_enabled=true scene_labels_path=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/scene_labels_frodobots_encoded.json $TNKEYS pixel_gan_weight=0.3 generator_action_z_guidance_weight=0.3 carn_align_reject=1.0 carn_align_local=true keep_last_n_checkpoints=6 pixel_gan_d_steps=5 pixel_gan_g_ramp=20 sample_interval=15  scene_shares=green:0.15,urban_other:0.02 scene_exclude_extra=indoor scene_max_uses=3 pixel_gan_g_delay=0 update_guard_abort=false update_guard_max_resyncs=1000000"
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/speed_dec16.sh
export AD_EXTRA_MORE="$AD_EXTRA_MORE sample_interval=60 sample_7chunk_enabled=true"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
