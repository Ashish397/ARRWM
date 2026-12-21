# Dec-17 TN "block match" (model/tn_block_match.py): the settings measured on 2026-12-17. Sourced by the smoke and the run
# launchers so both use the same keys. TNBM_W = overall strength (stat_anchor_loss_weight), set by the caller.
#   search +-6 cells, +-6 latent steps; pick = corr - 0.02*distance; gate corr >= 0.41 and 2 agreeing neighbours;
#   loss level 1.4 / contrast 4.1 / pattern 1.0 on matched blocks, divided by all blocks. The stat_anchor_*_weight keys of
#   the run-1d line are not read by this mode.
# Batch 8 (2 nodes): scene_planned_draws_per_class=512 keeps the scene repeat cap, and so the scene mix, at the value the
#   16-GPU runs had (it is otherwise derived from max_steps * world_size and would double every scene's cap).
export TNBM_KEYS="stat_anchor_loss_weight=${TNBM_W:?set TNBM_W} stat_anchor_mode=block_match tn_bm_ry=6 tn_bm_rx=6 tn_bm_rt=6 tn_bm_lam=0.02 tn_bm_tau=0.41 tn_bm_min_neighbours=2 tn_bm_neighbour_tol=1 tn_bm_w_level=1.4 tn_bm_w_contrast=4.1 tn_bm_w_pattern=1.0 dmd_42f_clean_match_enabled=false scene_planned_draws_per_class=512"
# The no-TN run's override line, verbatim (tn_r1d_notn_dec15.sbatch), so this run = no TN + the keys above.
export NOTN_LINE="encoded_root=/projects/u6ye/fbots/frodobots_encoded holdout_zarr_list=configs/holdout_rides_run2.txt scene_sampler_enabled=true scene_labels_path=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/scene_labels_frodobots_encoded.json stat_anchor_loss_weight=0.1 stat_anchor_M2_short_weight=1.108 stat_anchor_TV_short_weight=3.548 stat_anchor_M1_short_weight=5.270e-7 stat_anchor_MEAN_short_weight=23.42 pixel_gan_weight=0.3 generator_action_z_guidance_weight=0.3 carn_align_reject=1.0 carn_align_local=true keep_last_n_checkpoints=6 pixel_gan_d_steps=5 pixel_gan_g_ramp=20 sample_interval=15  scene_shares=green:0.15,urban_other:0.02 scene_exclude_extra=indoor scene_max_uses=3 pixel_gan_g_delay=0 update_guard_abort=false update_guard_max_resyncs=1000000 stat_anchor_loss_weight=0.0"
