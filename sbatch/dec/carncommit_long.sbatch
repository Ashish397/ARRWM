#!/bin/bash
# --- sbatch/dec copy (2026-12-03) -------------------------------------------
# Copied from the September launcher of the same name one folder up, with
# ONLY path changes (/scratch/u6qf/...ARRWM_straggler -> u6ye locations) and nothing else.
# The recipe strings are untouched. Run through sbatch/dec/dmd_mse_*_dec03.sbatch.
# ----------------------------------------------------------------------------
# =====================================================================
# CARN IN-PLACE COMMIT DE-DRIFT -- MECHANISM SMOKE (docs/CARN_FINAL_PLAN.md)
#
# CLONE of sbatch/gansig_carn_fwd.sbatch (the in-flight CARN arm), with
# ONLY these deltas:
#   MAXSTEPS 200 -> 40                (mechanism check, not an effect study)
#   checkpoint_interval 50 -> 1000    (no checkpoints wanted from a smoke)
#   + forward_noiser_cycle_enabled=true
#       ENABLING KNOB, not the treatment. The de-drift operator needs a
#       corrector network; in the default fn_pair_mode='r1_vs_r2' regime
#       that is the dedicated REVERSE noiser G, which only exists when the
#       cycle is on (model/dmd_action_forcing.py:2835). gansig_carn_fwd
#       already satisfies every one of the cycle's preconditions
#       (forward_noiser_enabled=true, loss_mode=teacher_feat,
#       forward_noiser_reverse=false last-wins), so this is the single
#       minimal addition that makes a corrector exist.
#   + reverse_noiser_dedrift_enabled=true
#       ENABLING KNOB. The shared gate on _dedrift_with_reverse_noiser.
#       NOTE: apply_to_flash / apply_to_real_target are deliberately LEFT
#       OFF, so the commit site is the ONLY place the operator acts and
#       nothing else in the run is confounded by it.
#   + reverse_noiser_dedrift_apply_to_commit=true    <-- THE TREATMENT
#       Set COMMITDEDRIFT=false to run the matched baseline arm.
#   + the level/steps/alpha knobs at their registered defaults, written
#     out explicitly so the log records them.
#
# WHAT TO WATCH (Risks 1-3 of the plan):
#   [CARN][commit-dedrift]  -- one-shot proof the operator fired, with
#                              rel|dz|. ABSENT => the flag did not reach
#                              the pipeline; the run proves nothing.
#   train/carn_commit_dedrift_applied  -- per-step counter (>0 every step).
#   train/carn_commit_dedrift_noop     -- must be ABSENT. Present => the
#                              helper's own gate declined every call.
#   forward_noiser_loss_raw / cycle terms -- nonzero and MOVING. Flat zero
#                              = the corrector is not training (Risk 3).
#   any NaN/Inf, d_loss collapse, latent-std collapse -- Risks 1-2.
# =====================================================================
# VARIANT: gansig_of  --  gansig_real + TWO One-Forcing divergences.
# = gansig_real, PLUS:
#   ladd_fake_sample_source=dmd  (divergence 3).  Today the disc's fake is
#       ``flash_dmd_gan_x0``, the x0 of a SEPARATE generator forward at t=60 --
#       a different sub-graph from the tensor DMD scores, so the adversarial
#       and distillation gradients reach the generator by two different routes.
#       'dmd' makes the fake ``score_image[:, band]``: literally the tensor
#       ``compute_distribution_matching_loss`` was handed, restricted to its
#       gradient_mask (dmd_action_forcing.py:11028+).  Real becomes
#       ``score_gt_target[:, band]`` -- still genuine GT, now the scorer's own
#       frame-locked counterpart with its clean-match offset.  disc_t follows
#       the band's exit rung instead of a fixed 60 (watch train/ladd_disc_t).
#       This is the single change most likely to move gan_dmd_grad_ratio,
#       because both losses then differentiate ONE sub-graph.
#       COST: the band is ~9 frames = 3 chunks, so ladd_n_pairs DROPS (2 for
#       gt_transition, 3 for gt_vs_fake).  Fewer, better-aligned pairs.
#   ladd_fake_backbone_grad_scale -> 0.1 = 1/(2 modes x 5 updates), i.e. NEUTRAL kick.
#   CORRECTED 16:15: was 0.25 (a 2.5x over-kick). This arm is therefore a PURE
#   divergence-3 arm (fake_sample_source=dmd) with NO divergence-1 component.
#       CHANGED 2026-08-25 by the coordinator, from the 0.25 this file
#       originally carried.  History, so nobody re-litigates it: 0.25 was
#       DELIBERATE, not a typo -- it was this arm's second treatment, a 2.5x
#       backbone kick testing One-Forcing divergence 1 (their disc IS the
#       fake-score backbone; ours gets a throttled trickle).  The coordinator
#       reverted it to the mode-neutral 0.1 (2 modes x 5 updates = 10 backwards,
#       10 x 0.1 = 1.0 = gantune_w1's total).  ACCEPTED, and arguably better
#       science: this arm is now a CLEAN SINGLE-VARIABLE test of
#       ladd_fake_sample_source=dmd, with the backbone kick held at w1's value.
#       CONSEQUENCE TO BE AWARE OF: divergence 1 ("raise the backbone kick")
#       is now tested by NO arm in this sweep.  It remains an open hypothesis
#       (H4 in analysis/gan_tuning/GAN_SIGNAL_WRITEUP.md), not a rejected one.
# RISK: dmd mode raises loudly on a bad band (RuntimeError, not a silent
# wrong pairing) -- that is by design; if it dies at step 20 read the message.
# wide_real is deliberately NOT stacked here so the dmd band geometry stays
# the only moving real-side variable.
#
# BACKBONE-KICK NORMALISATION.  Two pair modes = 10 adversarial backwards into
# the fake-score backbone per step (2 modes x gan_updates_per_step=5), and the
# backbone receives their SUM (model/dmd_action_forcing.py:508-525).  The
# mode-neutral value is 1/(n_modes x gan_updates_per_step) = 1/10 = 0.1, which
# reproduces w1's total kick of 5 x 0.2 = 1.0.  All three gansig arms now use
# 0.1.  0.1 here is NOT a reduction from w1 -- it is the SAME total kick,
# re-normalised for the second pair mode.
# GAN-SIGNAL SWEEP (2026-08-25).  analysis/gan_tuning/GAN_SIGNAL_WRITEUP.md
# Forked from sbatch/gantune_w1.sbatch; gan_loss_weight=1.0 and
# ladd_r1_gamma=10.0 are HELD AT w1's VALUES so these arms are directly
# comparable to the running weight ladder.  The ONLY things that move are the
# pair-mode / One-Forcing knobs listed in this arm's paragraph above.
#
# FACT ESTABLISHED FROM CODE FIRST (do not re-litigate):  the disc ALREADY
# sees real dataset latents today.  gt_transition's real side is
# ``gt_latents_window.detach()`` (trainer:10069) = ``state["ride_latents_window"]
# [:, chunk_lo:chunk_hi]`` (trainer:17180) = ``ride["latents"]``, the VAE-encoded
# dataset footage (trainer:18302/18324).  Real and fake are re-noised
# SYMMETRICALLY at disc_t_int = flash_dmd_gan_t = 60 (trainer:11666-11670).
# So these arms are NOT "give the GAN real data" -- they are "give it MORE and
# DIFFERENTLY-SAMPLED real data, at a second granularity".
# =====================================================================
# GAN-TUNING SWEEP (2026-08-25).  analysis/gan_tuning/PLAN.md
#
# SIMPLE BASE = smk_v6's effective (last-wins) override set with the CARN
# forward-noiser STRIPPED, i.e. exactly the parent recipe
# sbatch/train_dmd3_roll.sbatch (rolling streaming DMD3 + LADD GAN on
# ladd_teacher_feat + flash-DMD) but carrying v6's AUDITED hyperparameters
# (fake_score_ema 0.0, lr/fake_lr 1e-5, r1_gamma 1.0 not 1e6, wavelet OFF).
# CARN off  ->  forward_noiser_enabled=false, forward_noiser_apply_gt_former
# =false, carn_recurse=false, carn_seam_affine_lambda=0.0  (the exact three
# CARN keys train_dmd3_roll.sbatch sets).  Everything else held FIXED across
# the sweep, so the GAN knobs are the ONLY moving part.
#
# HELD FIXED IN EVERY ARM (do not vary):
#   ODE_CKPT   = ode14e_pilot run3 step-400   (NOT dmd3kl-200)
#   real_guidance_scale      = 0.0
#   carn_seam_affine_lambda  = 0.0
#   ladd_wavelet_hf_enabled  = false   (wavelet HF kills the gt_transition GAN)
#   stat_anchor_loss_weight  = 1.0     (0.0 collapses the run to black ~step 61)
#   gan_backbone=ladd_teacher_feat, ladd_feature_source=fake,
#   ladd_fake_backbone_trainable=true, ladd_gt_transition_match=false
#   dfake_gen_update_ratio=5, streaming_fake_updates_per_gen=4
#
# JUDGE BY (grep GAN-HEALTH):
#   d_loss   healthy 0.25-0.55.  ->0.005 = disc saturated (it has won).
#   gap = d_real - d_fake   healthy ~1-3.  >5 = saturated.
#   ratio (train/gan_dmd_grad_ratio, WEIGHTED gan grad / DMD grad at the last
#          trainable generator param)   target band 0.05-0.20, held ACROSS the
#          run.  <0.01 = GAN irrelevant.  >1 = GAN dominating DMD.
#   r1     must be NON-ZERO once ladd_r1_every_n_steps=1 (in the current
#          unmatched arms it reads exactly 0 at every logged step).
#   disc_skipped must be 0 after gan_disc_start_step.
#   backbone_grad_norm  spikes to 50-500 = the disc host is being kicked.
#   + the sample videos every 15 steps (7-chunk 168f rollout) = collapse check.
# =====================================================================
# =====================================================================
# LONG RUN (2026-08-26 19:40) -- BYTE-IDENTICAL CLONE of
# sbatch/carncommit_smoke2.sbatch except for: job-name, DARM default, and
# MAXSTEPS default 40 -> 200.  BOTH arms of the on/off pair run THIS SAME
# FILE; the ONLY difference between them is the COMMITDEDRIFT env var
# (and DARM, which touches only log_dir/run_name, never the recipe).
#
# WHY 200 AND NOT THE REQUESTED 300.  Holder wall-clock, not choice.  At
# launch time the only genuinely idle 2-node holders were 6143212/6143213,
# both of which EndTime=2026-08-26T21:04:42 -- ~84 min away.  Measured rate
# on the 40-step pair (steps 11->31, sample videos included) is 23-26 s/step,
# so 200 steps ~= 82 min and 300 steps ~= 123 min, which does not fit.  The
# two longer-lived holders (6144621/6144623, EndTime 23:03) were both
# RUNNING the concurrent pixvgg GAN-campaign arms and are not ours to take.
# 200 steps still clears the objective: the correction ladder's call=200
# rung is reached around step ~100 (call=50 fired between step 21 and 31 in
# the 40-step run, i.e. ~1.9 commit calls per step), so 200 steps reaches
# call ~= 380 -- nearly 2x past the rung we needed.
# =====================================================================
#SBATCH --job-name=carncommit-long
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:10:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/scratch/u6ye/as1748.u6ye/ARRWM/logs/%x_%j.out
#SBATCH --error=/scratch/u6ye/as1748.u6ye/ARRWM/logs/%x_%j.err
set -e -o pipefail
cd /scratch/u6ye/as1748.u6ye/ARRWM
DARM=${DARM:-carncommit_long_on}
ODE_CKPT=${ODE_CKPT:-/scratch/u6ye/as1748.u6ye/ARRWM/logs/ode14e_pilot/run3_flip2_rollkl10k/action_ode_step0000400.pt}
# WALL-CLOCK ARITHMETIC (2-node holder, measured on the CARN arms this is
# forked from -- v6na step21->step71 = 1629 s / 50 = 32.6 s/step; v6seam
# = 32.0 s/step; 6allon = 33.1 s/step, all INCLUDING the sample_interval=15
# video renders).  Stripping CARN can only make it faster, so budget the
# CARN number: 200 steps x 33 s = 6600 s = 110 min, + ~5 min boot
# (srun overlay + model load + first ride) = ~115 min ~ the 2 h target.
MAXSTEPS=${MAXSTEPS:-200}
DEXTRA=${DEXTRA:-}
CONFIG=configs/action_forcing_phase3_dmd.yaml
LOGDIR=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_${DARM}
WANDB_SAVE_DIR=wandb
# The transferred environment contains the standalone arrwm prefix but not a
# Miniforge base installation, so there is no base conda activation script.
export PATH="/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin:$PATH"
CACHE_DIR='/scratch/u6ye/as1748.u6ye/frodobots/hf_cache'
export HF_HOME=$CACHE_DIR HF_HUB_CACHE=$CACHE_DIR HUGGINGFACE_HUB_CACHE=$CACHE_DIR TRANSFORMERS_CACHE=$CACHE_DIR
export TORCH_HOME=/scratch/u6ye/as1748.u6ye/torch_home
export ARRWM_ACTION_ENCODER=pca_raw
export TMPDIR=/tmp
unset LOCALDIR APPTAINER_CACHEDIR
export ARRWM_MANIFEST_PICKLE=${AD_MANIFEST_PICKLE:-/scratch/u6ye/as1748.u6ye/ARRWM/analysis/.dmd_weunz_manifest_min69.pt}   # Dec-12: overridable (wider data)
# The transferred manifest stores its original u6ex absolute zarr paths.
# Remap them at open time; the dataset tensors and manifest remain immutable.
export ARRWM_ZARR_REMAP="/projects/u6ex/fbots/frodobots_encoded_weunz=/projects/u6ye/fbots/frodobots_encoded_weunz;/projects/u6ex/fbots/frodobots_encoded_weu_holdout=/projects/u6ye/fbots/frodobots_encoded_weu_holdout"
export ARRWM_ZARR_SEARCH_PATH="${AD_ZARR_SEARCH_PATH:-/projects/u6ye/fbots/frodobots_encoded_weunz:/projects/u6ye/fbots/frodobots_encoded_weu_holdout}"   # Dec-12: overridable
mkdir -p "$LOGDIR" logs
MASTER_ADDR=${ARRWM_MASTER_ADDR:-$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)}
MASTER_PORT=${ARRWM_MASTER_PORT:-$((29500 + SLURM_JOB_ID % 16000))}
export NCCL_CROSS_NIC=1 NCCL_SOCKET_IFNAME=hsn NCCL_DEBUG=WARN NCCL_IB_TIMEOUT=50
# Several otherwise-clean two-node allocations exposed a large asymmetric
# driver-unattributed reservation on rank 4 / node-2 GPU 0. Disabling NVLS
# removed that reservation (all eight ranks balanced with ~42 GiB free) and
# allowed step 0 plus video decode to complete. Transport-only workaround;
# callers can still explicitly opt back in with NCCL_NVLS_ENABLE=1.
export NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
echo "[ARRWM-PROVENANCE] HEAD=$(git rev-parse HEAD) tree=$(git stash create 2>/dev/null || echo CLEAN) srcmd5=$(cat model/dmd_action_forcing.py model/anti_collapse.py model/ladd_disc.py pipeline/action_forcing_training.py trainer/causal_action_forcing_train.py | md5sum | cut -d' ' -f1)"
git status --porcelain | sed -n "1,20p"   # dec03: head -20 raised SIGPIPE (rc 141) under pipefail once the tree had >20 changed paths
echo "GANSIG arm=$DARM ckpt=$ODE_CKPT steps=$MAXSTEPS nodes=$SLURM_NNODES $(date)"
echo "[CARNCOMMIT-PROV] DARM=$DARM COMMITDEDRIFT=${COMMITDEDRIFT:-<unset>} -> reverse_noiser_dedrift_apply_to_commit=${COMMITDEDRIFT:-true} (cross-check against the config dump line 'reverse_noiser_dedrift_apply_to_commit:')"
echo "[GANSIG-KNOBS] arm=gansig_gtvf_dmd force_clean=true gtvf_only=true carn=decoupled critic=frozen src=dmd gan_loss_weight=1.0 gan_lr=2e-5 gan_updates_per_step=5 gan_warmup_steps=25 ladd_r1_gamma=10.0 ladd_r1_every_n_steps=1 ladd_r1_num_samples=3 ladd_fake_backbone_grad_scale=0.1 ladd_gt_transition_enabled=false ladd_gt_vs_fake_enabled=TRUE ladd_gt_vs_fake_all_pairs=false ladd_gt_vs_fake_wide_real=false ladd_adjacent_chunks_enabled=false ladd_fake_sample_source=DMD ladd_readout=ladd(default) ladd_disc_micro_batch_groups=8"
echo "[S7-GRAPH] live source forces aux_train_trailing_chunk=true dmd_42f_supervise_last=true; resolved trainer config is authoritative"

# Holder experiments may supply a one-node/exclusive step placement through
# ARRWM_SRUN_ARGS.  Production leaves it empty and retains the historical
# allocation-wide srun byte-for-byte.
srun ${ARRWM_SRUN_ARGS:-} torchrun \
  --nnodes=$SLURM_NNODES \
  --nproc_per_node=4 \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_backend=c10d \
  --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
  trainer/causal_action_forcing_train.py \
  --config $CONFIG \
  --override \
    log_dir=$LOGDIR \
    wandb_dir=$WANDB_SAVE_DIR \
    wandb_project=longlive-phase-3 \
    max_steps=$MAXSTEPS \
    checkpoint_interval=${CKPT_EVERY:-1000} \
    keep_last_n_checkpoints=4 \
    save_full_checkpoint=false \
    encoded_root=/projects/u6ye/fbots/frodobots_encoded_weunz \
    caption_root=/projects/u6ye/fbots/frodobots_captions/train \
    motion_root=/projects/u6ye/fbots/frodobots_motion \
    cotracker_source_dir=/scratch/u6ye/as1748.u6ye/torch_home/hub/facebookresearch_co-tracker_main \
    cotracker_checkpoint_path=/scratch/u6ye/as1748.u6ye/torch_home/hub/checkpoints/scaled_offline.pth \
    holdout_zarr_list=configs/holdout_rides.txt \
    holdout_eval_root=/projects/u6ye/fbots/frodobots_encoded_weu_holdout \
    holdout_eval_mode=cycle \
    sample_7chunk_enabled=true \
    max_ride_frames=900 \
    max_ride_frames_random=false \
    seed=1234 \
    ema_start_step=30 \
    action_teacher_mode="off" \
    action_critic_aux_enabled=false \
    state_probe_aux_enabled=false \
    generator_action_z_guidance_weight=0.0 \
    lora_action_critic_z_guidance_weight=0.0 \
    action_dims=[0,1] \
    action_critic_dims=[0,1] \
    denoising_step_list=[1000,625,357.142857,208.333333] \
    max_rolls_per_ride=4 \
    dfake_gen_update_ratio=5 \
    model_kwargs.local_attn_size=21 \
    num_workers=0 \
    sample_fps=16 \
    boundary_vae_roundtrip=false \
    local_attn_size_schedule=[[0,21]] \
    infinity_rope=true \
    seed_prefill_mode=real \
    kv_cache_seed_headroom=true \
    real_teacher_causal_mask=false \
    real_guidance_scale=0.0 \
    dmd_context_clean_frames=9 \
    streaming_chunk_size=18 \
    dmd_loss_weight=1.0 \
    dmd_loss_start_step=0 \
    dmd_loss_warmup_steps=20 \
    dmd_normalization_enabled=true \
    dmd_mae_gate_enabled=true \
    dmd_mae_gate_min_weight=1.0 \
    dmd_mae_gate_r_full=2.0 \
    dmd_mae_gate_ema=0.0 \
    dmd_mae_gate_exponent=0.75 \
    dmd_sample_at_rungs=true \
    dmd_real_traj_enabled=false \
    dmd_real_traj_max_steps=6 \
    dmd_debug_step=208 \
    stat_anchor_loss_weight=${STAT_ANCHOR:-1.0} \
    stat_anchor_mode=gt_window \
    stat_anchor_use_clean_match_offset=true \
    stat_anchor_match_k=2 \
    stat_anchor_M2_short_weight=0.1 \
    stat_anchor_M2_long_weight=0.0 \
    stat_anchor_TV_short_weight=0.1 \
    stat_anchor_TV_long_weight=0.0 \
    stat_anchor_M1_short_weight=6e-8 \
    stat_anchor_M1_long_weight=0.0 \
    stat_anchor_MEAN_short_weight=0.9 \
    stat_anchor_MEAN_long_weight=0.0 \
    stat_anchor_SOS_short_weight=0.0 \
    stat_anchor_SOS_long_weight=0.0 \
    stat_anchor_STD_short_weight=0.0 \
    stat_anchor_STD_long_weight=0.0 \
    stat_anchor_rel_tol_short=0.0 \
    stat_anchor_rel_tol_long=0.0 \
    dmd_ar_head_commit=student \
    dmd_asymmetric_scoring_enabled=false \
    dmd_42f_enabled=true \
    dmd_42f_2chunk=false \
    dmd_42f_seed_last=false \
    dmd_42f_gt_after_chunks=${D42_AFTER:-1} \
    dmd_42f_rand_sup_slot=false \
    dmd_42f_allsup=false \
    dmd_42f_gt_anchor=true \
    dmd_42f_num_chunks=${D42_NS:-4} \
    dmd_42f_fix_clean_counterpart=false \
    dmd_42f_clean_drift_enabled=false \
    dmd_42f_clean_match_enabled=true \
    dmd_42f_clean_match_max_drift_frames=12 \
    dmd_42f_clean_match_min_improve=0.15 \
    dmd_42f_clean_match_forward=false \
    dmd_42f_clean_match_forward_only=true \
    dmd_42f_rolling_sup_new=true \
    dmd_42f_allroll_student_ctx=true \
    dmd_only_first_chunk_per_ride=false \
    num_chunks_roll_forward=3 \
    streaming_min_new_frame=9 \
    streaming_max_length=60 \
    motion_start_threshold=5.0 \
    fake_score_lora_enabled=false \
    real_teacher_train_online=false \
    dmd_frozen_teacher_pass_enabled=false \
    real_score_ema_weight=0.0 \
    aux_teacher_loss_weight=0.0 \
    aux_real_clean_x_source=gt \
    aux_noisy_from_raw_gt=true \
    aux_clean_x_random_window=false \
    use_8bit_adam=true \
    gen_gradient_checkpointing=true \
    real_score_gradient_checkpointing=true \
    fake_score_gradient_checkpointing=true \
    strict_ode_load=true \
    ode_generator_checkpoint=$ODE_CKPT \
    v14_teacher_checkpoint=/scratch/u6ye/as1748.u6ye/ARRWM/logs/v14e_pca8_raw/causal_lora_step0005000.pt \
    student_phase_lora_enabled=false \
    forward_noiser_enabled=false \
    carn_recurse=false \
    forward_noiser_apply_gt_former=false \
    carn_seam_affine_lambda=0.0 \
    ladd_gt_match_frames=0 \
    flash_dmd_enabled=true \
    flash_dmd_gan_t=60 \
    gan_enabled=true \
    gan_backbone=ladd_teacher_feat \
    gan_gate_couple_enabled=false \
    gan_max_grad_norm=10.0 \
    gan_disc_start_step=20 \
    gan_critic_warmup_steps=20 \
    gan_warmup_shape=linear \
    ladd_r1_normalize_tokens=true \
    ladd_r1_unified_cadence=false \
    ladd_r1_num_samples=3 \
    ladd_r1_sigma=0.01 \
    ladd_feature_blocks=[0,2,4,8,29] \
    ladd_proj_dim=256 \
    ladd_cmap_dim=0 \
    ladd_use_prompt_cond=false \
    ladd_scalar_output=false \
    ladd_freeze_projector_mixing=true \
    ladd_use_csm=true \
    ladd_disc_head_kernel=3 \
    ladd_disc_loss_weight=1.0 \
    ladd_diff_aug_policy=flip,translation \
    ladd_gt_transition_enabled=true \
    ladd_gt_transition_match=false \
    ladd_gt_vs_fake_enabled=true \
    ladd_adjacent_chunks_enabled=false \
    ladd_wavelet_hf_enabled=false \
    ladd_wavelet_hf_augment=false \
    ladd_feature_source=fake \
    ladd_fake_backbone_trainable=true \
    ladd_fake_backbone_grad_norm_every=1 \
    ladd_defer_disc_update=true \
    ladd_disc_micro_batch_groups=8 \
    ladd_gen_guidance_micro_batch_groups=8 \
    lr=1e-5 \
    fake_lr=1e-5 \
    streaming_fake_updates_per_gen=4 \
    fake_score_ema_weight=0.0 \
    fake_score_init_from_teacher=true \
    dmd_grad_target_norm=1.0 \
    gan_grad_telemetry_every=1 \
    gan_real_diversity_log=true \
    texture_tripwire_every=1 \
    gan_loss_weight=1.0 \
    gan_lr=2e-5 \
    gan_updates_per_step=5 \
    gan_warmup_steps=25 \
    ladd_disc_force_clean=true \
    ladd_r1_gamma=10.0 \
    ladd_r1_every_n_steps=1 \
    ladd_fake_backbone_grad_scale=0.1 \
    ladd_gt_vs_fake_weight=1.0 \
    ladd_gt_transition_weight=1.0 \
    ladd_fake_sample_source=dmd \
    $DEXTRA \
    ladd_gt_transition_enabled=false \
    ladd_gt_vs_fake_enabled=true \
    ladd_fake_backbone_grad_scale=0.2 \
    action_critic_aux_enabled=true \
    action_critic_freeze=true \
    action_critic_checkpoint=/scratch/u6ye/as1748.u6ye/ARRWM/logs/v14e_pca8_raw/causal_lora_step0005000.pt \
    action_critic_dims=[0,1] \
    action_teacher_mode=off \
    generator_action_z_guidance_weight=0.3 \
    z_guidance_warmup_steps=50 \
    ladd_gside_checkpoint_recover=true \
    ladd_action_origin_track_slice=true \
    ladd_action_origin_log=true \
    gan_health_show_r1_fire_rate=true \
    gan_health_show_hold_step=true \
    ladd_match_distance_log=true \
    ladd_backbone_grad_scale_check=true \
    forward_noiser_enabled=true \
    forward_noiser_apply_decoupled=true \
    forward_noiser_apply_gt_former=true \
    forward_noiser_chain_levels=true \
    forward_noiser_former_mode=weak \
    forward_noiser_reverse=true \
    forward_noiser_loss_mode=teacher_feat \
    forward_noiser_apply_gt_level=1 \
    carn_recurse=false \
    forward_noiser_reverse=false \
    forward_noiser_cycle_enabled=true \
    reverse_noiser_dedrift_enabled=true \
    reverse_noiser_dedrift_apply_to_commit=${COMMITDEDRIFT:-true} \
    reverse_noiser_dedrift_level=1 \
    reverse_noiser_dedrift_min_level=1 \
    reverse_noiser_dedrift_steps=1 \
    reverse_noiser_dedrift_alpha0=1.0 \
    reverse_noiser_dedrift_alpha_decay=0.5 \
    aux_train_trailing_chunk=true \
    dmd_42f_supervise_last=true \
    run_name=dmd10k_${DARM}_j${SLURM_JOB_ID}

echo "GANSIG $DARM completed $(date)"
