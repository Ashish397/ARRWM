#!/bin/bash
# Dec-18 CONTROL (user: "Ok run the control"): the stopped run j9569525's settings line with ONLY these changes:
#   1. tn_bm_final_pass=false          TN back on the random exit pass (the question the control answers)
#   2. tn_bm_track_monotone=true       user: "For the control can you put in the never backwards rule" / "Stay or
#                                      forwards, accumulated pointer": a chunk's real start stays on the previous chunk's
#                                      or moves forward by at most 2 chunks' worth (offset D-3 .. D+3 per chunk)
#   3. tn_bm_unm_w_std=0 tn_bm_unm_w_tv=0   user: "Take out std and tv on the control as well" (see 6)
#   4. generator_action_z_guidance_weight=1  user: "Action weight needs to go to 1 on control too"
#   5. action_critic_train_any_pass=true     user: "the action critic can be trained in any of the exit passes ... for both control and new run"
#   7. stat_anchor_loss_weight=10             user: "TN to 10 not 50 for both of them"
#   6. tn_bm_unm_w_mean=0 tn_bm_unm_w_m1=0.15  user: "change the unmatched mean to the old m1 as we had it for control" (0.15 = the
#                                      weight that gives M1 the gradient the mean term had at 0.39, local calibration)
# Unchanged from j9569525: per-block search +-6 cells / +-2 steps around the pointer, gate 0.41 + 2 neighbours,
#   8. pixel_gan_extra_chunks=0               user: "Take out the extra gan stuff from the control as well"
#   9. z_guidance_warmup_steps=50             to match the frame-match run (user: "It's basically frame level vs block level")
# The action loss itself already acts on every exit pass and never on the final pass.
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_bm_keys.sh      # NOTN_LINE (TNBM_W is required there; unused here)
export TNCTRL_TN="stat_anchor_loss_weight=10 stat_anchor_mode=block_match tn_bm_ry=6 tn_bm_rx=6 tn_bm_rt=2 tn_bm_lam=0.02 tn_bm_tau=0.41 tn_bm_min_neighbours=2 tn_bm_neighbour_tol=1 tn_bm_w_level=1.4 tn_bm_w_contrast=4.1 tn_bm_w_pattern=1.0 tn_bm_track=true tn_bm_track_rt=10 tn_bm_track_min_blocks=1 tn_bm_track_tail=150 tn_bm_track_monotone=true tn_bm_unm_w_mean=0 tn_bm_unm_w_m1=0.15 tn_bm_unm_w_std=0 tn_bm_unm_w_tv=0 tn_bm_unm_min_cells=64 tn_bm_final_pass=false dmd_42f_clean_match_enabled=false scene_planned_draws_per_class=512"
export TNCTRL_CRIT="action_critic_aux_enabled=true action_critic_freeze=false action_teacher_mode=all teacher_action_encoder=pca_raw critic_v14e_8d=true action_critic_pass1_train=true action_critic_train_any_pass=true action_teacher_inchunk_steps=true generator_action_z_guidance_weight=1 critic_updates_per_step=2 action_critic_z_loss_weight=0.5 critic_lr=1.06e-4 critic_beta1=0.9 critic_beta2=0.999 critic_weight_decay=0.01 critic_max_grad_norm=1.0 z_guidance_warmup_steps=50 cotracker_source_dir=/scratch/u6ye/as1748.u6ye/torch_home/hub/facebookresearch_co-tracker_main cotracker_checkpoint_path=/scratch/u6ye/as1748.u6ye/torch_home/hub/checkpoints/scaled_offline.pth"
export TNCTRL_GAN="pixel_gan_extra_chunks=0"
export TNCTRL_KEYS="$TNCTRL_TN $TNCTRL_CRIT $TNCTRL_GAN"
