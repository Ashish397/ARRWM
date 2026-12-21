# Dec-18 run recipe (user spec 2026-12-18): no-TN line + TN v2 (tracked block match + unmatched statistics) + ONLINE action
# critic trained on pass-1 iterations + 2 extra discriminator chunks. Sourced by the smoke and the run launcher.
# REVISED 2026-12-18 14:20 (user, after j9569525 s200 eval: colour/brightness drift + oversharpening): TN back on the EXIT pass
# (tn_bm_final_pass=false), unmatched std weight 0, action guidance weight 1; unmatched cells: mean OUT, old M1 IN
# (per-channel energy, tn_bm_unm_w_m1=0.15 = the gradient the mean term had at 0.39; 80 healthy real pairs, 6 rides).
# Comment lines below describe the first launch.
# REVISED AGAIN 2026-12-18 ~15:30 (user): the per-block search, neighbour rule and unmatched-cell terms are OUT.
#   TN = frame match (model/tn_frame_match.py) on the EXIT pass: one real frame per generated frame, time never
#   backwards (stay, or up to 2 usable real frames forward; never the seed), one whole-frame shift (+-3 rows, +-6
#   columns), level 1.4 / contrast 4.1 / pattern 1.0 on the overlap, per-block gate corr >= 0.60 (0.46% of blocks of
#   unrelated rides pass; 0.52 = 1%), a frame whose best residual is >= 0.68 (1% of unrelated frames are below)
#   found nothing and moves on at real speed. Strength 10 (user 2026-12-18: "turn down the tn from 50 to 10";
#   offline estimate: gradient ~0.004 while the rollout follows the ride).
#   Critic: online, trained on EVERY iteration's exit pass (action_critic_train_any_pass), weight 1, warm-up 50.
#   GAN: no extra chunks (as the no-TN run).
#   LATER 2026-12-18 (user): tn_fm_carn_local=true = "do the dt and then fix it in the last mile like we do for CARN's matcher"
#   (carn_align.estimate_local per-tile dx/dy on top of the whole-frame shift; the prediction is warped, as in CARN);
#   tn_fm_w_m1=0.15 = "if the gate vetoes, then find the closest frame and put m1 on it" (whole-frame old M1 against the
#   picked real frame, weighted by the share of the frame the gate vetoed).
#   TN: strength 50, summed over matched blocks / all blocks; level 1.4 / contrast 4.1 / pattern 1.0 (squared error);
#       search +-6 cells; time offset tracked per chunk from the rollout start (+-10 latents = 2 s per chunk, largest count
#       wins, ties to the nearest offset, hold when nothing matches), block search +-2 latents around it; unmatched cells:
#       per-channel mean 0.39 / std 0.87 / TV 0.88 against the single real frame at the tracked time; real pool tail 150.
#       Applied to the FINISHED chunk (last pass's output, the GAN's surface), not the exit pass (user 2026-12-18).
#   Critic: online (v14e weights as the start), guidance weight 10 (user 2026-12-18, confirmed after the smoke: 0.1-0.5 of the GAN gradient) on the random exit pass only, ramped 0->10 over the first 20 steps (same ramp as
#       the DMD weight, dmd_loss_warmup_steps=20; user 2026-12-18); trained only when the exit pass is pass 1 (warm decode of the 7-chunk pass-1 output -> CoTracker3 ->
#       PCA code, steps grouped inside each chunk); paper-1 critic settings: 2 updates, z-loss weight 0.5, lr 3e-4 at
#       batch 64 scaled by sqrt(batch) -> 1.06e-4 at batch 8, betas (0.9, 0.999), weight decay 0.01, clip 1.0.
#   GAN: 2 extra real + 2 extra generated chunks for the discriminator (pixel_gan_extra_chunks=2).
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_bm_keys.sh      # NOTN_LINE (TNBM_W is required there; unused here)
export TNBM2_TN="stat_anchor_loss_weight=10 stat_anchor_mode=block_match tn_bm_w_level=1.4 tn_bm_w_contrast=4.1 tn_bm_w_pattern=1.0 tn_bm_frame=true tn_fm_max_step=2 tn_fm_max_dy=3 tn_fm_max_dx=6 tn_fm_lam=0.02 tn_fm_tau=0.6 tn_fm_lost_resid=0.68 tn_fm_carn_local=true tn_fm_w_m1=0.15 tn_bm_track=true tn_bm_track_tail=150 tn_bm_unm_w_mean=0 tn_bm_unm_w_std=0 tn_bm_unm_w_tv=0 tn_bm_unm_w_m1=0 tn_bm_final_pass=false dmd_42f_clean_match_enabled=false scene_planned_draws_per_class=512"
export TNBM2_CRIT="action_critic_aux_enabled=true action_critic_freeze=false action_teacher_mode=all teacher_action_encoder=pca_raw critic_v14e_8d=true action_critic_pass1_train=true action_critic_train_any_pass=true action_teacher_inchunk_steps=true generator_action_z_guidance_weight=1 critic_updates_per_step=2 action_critic_z_loss_weight=0.5 critic_lr=1.06e-4 critic_beta1=0.9 critic_beta2=0.999 critic_weight_decay=0.01 critic_max_grad_norm=1.0 z_guidance_warmup_steps=50 cotracker_source_dir=/scratch/u6ye/as1748.u6ye/torch_home/hub/facebookresearch_co-tracker_main cotracker_checkpoint_path=/scratch/u6ye/as1748.u6ye/torch_home/hub/checkpoints/scaled_offline.pth"
export TNBM2_GAN="pixel_gan_extra_chunks=0"
export TNBM2_KEYS="$TNBM2_TN $TNBM2_CRIT $TNBM2_GAN"
