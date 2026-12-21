#!/bin/bash
# Dec-05 TN exploration (R0 gate, E3 stationary no-TN, E1 rolling no-TN branch, E2 rolling seed-anchor branch).
# Reuses the Dec-03 environment (paths, inputs, clean-env, srcmd5, GPU drain) and overrides the campaign dir.
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/dmd_mse_env.sh
export TN_CAMP=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore
export TN_STATE=$TN_CAMP/state
export DEC03_CAMP=/projects/u6ye/as1748.u6ye/iclr_dec/dmd_mse      # gate_check.py, expected/, extract_wandb_history.py
# Run names: all new, so nothing existing can be resumed or overwritten.
export TN_GATE_DARM=phase3_stationary_definitive_8n_no_gan_klgate_dec05
export TN_E3_DARM=phase3_stationary_definitive_8n_no_gan_notn_klinit_gbs32_dec05
export TN_E1_DARM=phase3_rolling_definitive_4n_no_gan_notn_branch200_gbs16_dec05
export TN_E2_DARM=phase3_rolling_definitive_4n_no_gan_seedanchor_branch200_gbs16_dec05
export TN_C_DARM=phase3_rolling_definitive_4n_no_gan_carnfix_branch200_gbs16_dec06
# Parent of E1/E2: the paper model's own August stationary step-200 checkpoint (job 6181509),
# uploaded from the local copy 2026-12-05, md5 aab7f4190489b4e3b7dc70ec6a7e82df.
export TN_PARENT_JOB=6181509
export TN_PARENT_CK=$DMD_CODE/logs/dmd10k_phase3_stationary_definitive_8n_no_gan_gbs32_2808/dmd10k_phase3_stationary_definitive_8n_no_gan_gbs32_2808_j6181509/phase1_step0000200.pt
export TN_PARENT_MD5=aab7f4190489b4e3b7dc70ec6a7e82df
# The only changes from the paper recipe (appended last; last value wins).
export TN_E3_EXTRA="stat_anchor_loss_weight=0.0"
export TN_E1_EXTRA="stat_anchor_loss_weight=0.0"
export TN_E2_EXTRA="stat_anchor_mode=seed_anchor"
export TN_C_EXTRA="carn_standalone_projector=true"   # Dec-06 CARN fix (trainer flag, default false)
# Dec-07 CARN arms (user: tests under 5-10 node-h to get CARN working):
#   CW : CARN-A, but CARN (F, G + Adam state) warm-started from the GAN-on base stationary step-200 checkpoint, where
#        CARN trained for 200 steps; the parent is the Aug no_gan step-200 checkpoint with ONLY those four entries swapped.
#   CNI: CARN-A with the internalisation loss off (attribution of CARN-A's harm).
export TN_CW_DARM=phase3_rolling_definitive_4n_no_gan_carnwarm_branch200_gbs16_dec07
export TN_CW_EXTRA="carn_standalone_projector=true"
export TN_CW_PARENT_DARM=phase3_stationary_definitive_8n_no_gan_carnwarm_gbs32_dec07
export TN_CW_PARENT_CK=$DMD_CODE/logs/dmd10k_${TN_CW_PARENT_DARM}/dmd10k_${TN_CW_PARENT_DARM}_j6181509/phase1_step0000200.pt
#   CWP: CW + reverse_noiser_preserve_moments=false (CARN may also correct per-channel level and contrast, the GAN-off
#        model's remaining defects; CW's CARN can only change texture).
export TN_CWP_DARM=phase3_rolling_definitive_4n_no_gan_carnwarm_nopreserve_branch200_gbs16_dec07
export TN_CWP_EXTRA="carn_standalone_projector=true reverse_noiser_preserve_moments=false"
#   REP: the August rolling recipe UNCHANGED from the same step-200 parent (replicate -> run-to-run noise floor for all
#        step-400 paired comparisons). EXTRA is empty.
export TN_REP_DARM=phase3_rolling_definitive_4n_no_gan_replicate_branch200_gbs16_dec07
export TN_REP_EXTRA=""
export TN_CNI_DARM=phase3_rolling_definitive_4n_no_gan_carnnoint_branch200_gbs16_dec07
export TN_CNI_EXTRA="carn_standalone_projector=true reverse_noiser_internalize_weight=0.0"

# Stop the training step once checkpoint $1 is complete (stable size 3 min, opens as zip); writes $2.
tn_watch_ckpt() {  # $1 checkpoint path, $2 done-marker, $3 job id
  local ck=$1 done=$2 job=$3 last=-1 since=0 sz now s
  while :; do
    sleep 30
    [ -f "$ck" ] || continue
    sz=$(stat -c %s "$ck" 2>/dev/null || echo -1); now=$(date +%s)
    if [ "$sz" != "$last" ]; then last=$sz; since=$now; continue; fi
    [ $((now - since)) -ge 180 ] || continue
    [ "$sz" -gt 1000000000 ] || continue
    "$DMD_PY" -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).namelist()' "$ck" 2>/dev/null || { last=-1; continue; }
    { echo "date=$(date -u +%FT%TZ) job=$job"; echo "checkpoint=$ck"; echo "bytes=$sz"; } > "$done"
    echo "[tn-watch $(date -u +%FT%TZ)] $ck complete ($sz bytes); stopping the training step"
    for s in $(squeue -h -s -j "$job" -o '%i' 2>/dev/null | grep -v -E '\.(batch|extern|interactive)$'); do scancel "$s" || true; done
    return 0
  done
}
# Dec-07 GAN-fix arm G2 (user: "Do all the fixes measurements and reruns. Get it working"). Same parent as REP (Aug no_gan
# stationary s200); the August rolling recipe + the GAN switched back on (the no_gan axis flags undone) with the fixes:
#   D input normalised per image (dcstd_grad_hp: no exposure/contrast, texture only), D lr 1e-3 -> 2e-4, fresh D from
#   step 200 with 20 D-only steps then a 30-step G ramp, generator scored on D-training-size tiles, latent GAN field with
#   per-(frame,channel) mean and contrast directions removed and RMS capped at 5e-4 (historical median ~2-5e-4), GAN term
#   on a random chunk each step. CARN kept exactly inert as in the paper model (carn_projector_off=true).
export TN_G2_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_branch200_gbs16_dec07
export TN_G2_GANON="gan_enabled=true gan_loss_weight=1.0 surrogate_decoder_shaped_enabled=true surrogate_decoder_fresh_disc_order=true pix_gan_weight=0.0175 ladd_gt_vs_fake_enabled=true"
export TN_G2_FIX="carn_projector_off=true gan_lr=2e-4 ladd_pixel_input_filter=dcstd_grad_hp pix_gen_query_tiles=true gan_field_latent_project=mean_scale gan_field_rms_cap=5e-4 pix_fake_select_mode=random_chunk"
export TN_G2_EXTRA="$TN_G2_GANON $TN_G2_FIX gan_disc_start_step=200 pix_gen_start_delay=20 gan_warmup_steps=30"
export TN_G2_SMOKE_EXTRA="$TN_G2_GANON $TN_G2_FIX gan_disc_start_step=0 pix_gen_start_delay=2 gan_warmup_steps=0"
# Dec-07 G3 = G2 + the two mid-scale fixes found after G2 was cancelled (G2 j9138325 stopped at startup):
#   (1) D VGG taps (relu1_2, relu2_2, RF <= ~16 px) also on 2x and 4x anti-aliased downsamples (ladd_pixel_multiscale=3);
#       held-out linear probe on real crops, 16-32 px band amplitude x0.8: 0.64 (single scale) -> 0.80 (3 scales).
#   (2) input filter dcstd_grad_bp64: same normalised forward view, but the generator cotangent is blocked only above
#       64 px wavelength (dcstd_grad_hp's B3 high-pass passed ~0.6% of the 16-32 px cotangent).
export TN_G3_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_branch200_gbs16_dec07
export TN_G3_FIX="carn_projector_off=true gan_lr=2e-4 ladd_pixel_input_filter=dcstd_grad_bp64 ladd_pixel_multiscale=3 pix_gen_query_tiles=true gan_field_latent_project=mean_scale gan_field_rms_cap=5e-4 pix_fake_select_mode=random_chunk"
export TN_G3_EXTRA="$TN_G2_GANON $TN_G3_FIX gan_disc_start_step=200 pix_gen_start_delay=20 gan_warmup_steps=30"
export TN_G3_SMOKE_EXTRA="$TN_G2_GANON $TN_G3_FIX gan_disc_start_step=0 pix_gen_start_delay=2 gan_warmup_steps=0"
# Dec-07 CWNI = CW (CARN warm-started from the GAN-on stationary s200 F/G) + no internalisation. Band test (j9138340):
#   CNI put the paper recipe's depth-wise grain build-up back at the real level (2-4 px +0.0..+0.2 log2 vs REP +1.0) but lost
#   mid-scale structure and added drift; CW removed most of CARN-A's drift harm and slightly improved mid-scale structure.
export TN_CWNI_DARM=phase3_rolling_definitive_4n_no_gan_carnwarm_noint_branch200_gbs16_dec07
export TN_CWNI_EXTRA="carn_standalone_projector=true reverse_noiser_internalize_weight=0.0"
# Dec-07 G3W = G3 with the generator-side GAN weight x4 (pix_gan_weight 0.0175 -> 0.07; last value wins). G3's logged
#   gan_dmd_grad_ratio at steps 226-251 was 0.0006-0.011 vs 0.005-0.11 for the September GAN-on arms: hedge against an
#   under-powered GAN term (dose-response with G3).
export TN_G3W_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w4_branch200_gbs16_dec07
export TN_G3W_EXTRA="$TN_G3_EXTRA pix_gan_weight=0.07"
# Dec-07 G3NI (claim-B ablation, user-requested): G3 with the drift protections OFF and everything else identical:
#   ladd_pixel_input_filter=none (raw critic input, full-band generator cotangent) and gan_field_latent_project=none.
#   Kept: multiscale=3 critic, tiles, random chunk, gan_lr 2e-4, field RMS cap 5e-4, start delay/ramp, pix_gan_weight 0.0175.
export TN_G3NI_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_noinv_branch200_gbs16_dec07
export TN_G3NI_EXTRA="$TN_G3_EXTRA ladd_pixel_input_filter=none gan_field_latent_project=none"
# Dec-07 Step A (user-approved): G3 (fixed GAN 1x) + stronger TN, to cancel the GAN's contrast/drift cost (G3 vs REP: contrast
#   +0.03..+0.09, drift +0.08..+0.23; G3W x4 contrast +0.09..+0.23 = dose-response). stat_anchor_loss_weight 1.0 -> 2.0 / 4.0.
export TN_G3T2_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_tn2_branch200_gbs16_dec07
export TN_G3T2_EXTRA="$TN_G3_EXTRA stat_anchor_loss_weight=2.0"
export TN_G3T4_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_tn4_branch200_gbs16_dec07
export TN_G3T4_EXTRA="$TN_G3_EXTRA stat_anchor_loss_weight=4.0"
# Dec-07 Step B: the paper's own rolling run (job 6185458), uploaded from the local mirror 2026-12-07; its step-1200 checkpoint
#   (same recipe, no GAN) is the matched control. P1 extra is filled in once Step A (G3T2 / G3T4) picks the TN level.
export TN_PAPER_ROLL_DARM=phase3_rolling_definitive_4n_no_gan_gbs16_3008_commitgan_rehab
export TN_PAPER_ROLL_JOB=6185458
export TN_PAPER_ROLL_CK=$DMD_CODE/logs/dmd10k_${TN_PAPER_ROLL_DARM}/dmd10k_${TN_PAPER_ROLL_DARM}_j${TN_PAPER_ROLL_JOB}/phase1_step0001000.pt
export TN_PAPER_ROLL_MD5=b815303c049eebde617c8a3a9542f2f6
# P1 (Step B): the fixed GAN 1x on the paper run from step 1000. PROVISIONAL TN level (x2) until Step A reports; the final value is
#   set here before submission. GAN schedule shifted to the resume point: D from 1000, generator term from 1020, ramp to 1050.
export TN_P1_DARM=phase3_rolling_definitive_4n_no_gan_posttrain_ganfix_s1000_gbs16_dec07
export TN_P1_EXTRA_OLD_GAN1X_NOCARN="$TN_G2_GANON $TN_G3_FIX gan_disc_start_step=1000 pix_gen_start_delay=20 gan_warmup_steps=30"
# (P1 is repointed below to GAN 4x + CARN CS5 on 2026-12-08; the line above is the original held recipe.)
# 2026-12-07 ~20:20Z user: "TN is not the lever. I think whatever it is at now is fine" -> P1 = G3 settings (TN x1), no TN change.
# Dec-07 CG4 (user: CARN must stabilise the GAN over time and fix its contrast/darkness; core contribution): GAN 4x (G3W
#   settings) + CARN TRAINING (no carn_projector_off -> the GAN disc's frozen-teacher projector feeds CARN), warm-started CARN
#   (CW parent = Aug no_gan s200 + GAN-on stationary s200 F/G/Adam), reverse_noiser_preserve_moments=false so CARN may correct
#   per-channel level/contrast (the darkening), commit correction + internalisation as in the recipe. Compare vs G3W.
export TN_CG4_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w4_carnwarm_nopreserve_branch200_gbs16_dec07
export TN_CG4_EXTRA="$TN_G2_GANON gan_lr=2e-4 ladd_pixel_input_filter=dcstd_grad_bp64 ladd_pixel_multiscale=3 pix_gen_query_tiles=true gan_field_latent_project=mean_scale gan_field_rms_cap=5e-4 pix_fake_select_mode=random_chunk gan_disc_start_step=200 pix_gen_start_delay=20 gan_warmup_steps=30 pix_gan_weight=0.07 reverse_noiser_preserve_moments=false"
# Dec-07 user: "gan weight at 2 would be nice? 1x a bit too little and what if 4x collapses it" -> CG4 (queued, not started)
#   replaced by a matched 2x pair: G3X2 = G3 with pix_gan_weight 0.035 (no CARN, control); CG2 = CG4 at 0.035 (GAN 2x + CARN).
export TN_G3X2_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w2_branch200_gbs16_dec07
export TN_G3X2_EXTRA="$TN_G3_EXTRA pix_gan_weight=0.035"
export TN_CG2_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w2_carnwarm_nopreserve_branch200_gbs16_dec07
export TN_CG2_EXTRA="$TN_G2_GANON gan_lr=2e-4 ladd_pixel_input_filter=dcstd_grad_bp64 ladd_pixel_multiscale=3 pix_gen_query_tiles=true gan_field_latent_project=mean_scale gan_field_rms_cap=5e-4 pix_fake_select_mode=random_chunk gan_disc_start_step=200 pix_gen_start_delay=20 gan_warmup_steps=30 pix_gan_weight=0.035 reverse_noiser_preserve_moments=false"
# Dec-08 CS4 = CARN v2 on the GAN 4x model (replaces CG4 after review j-agent: G was trained by per-pixel L1 on
#   random-exit, 2-step-gap, pose-misaligned pairs -> blur; GroupNorm conv G blind to level; dose ~25% of one step).
#   G = StatsCARN (per-channel scale/shift + channel mixing from the chunk's own stats; cannot blur; level-free),
#   trained with the pose-robust statistics loss (mean, log-std, channel covariance) on ONE-step pairs (3 vs 2 real seed
#   chunks) of FINISHED chunks (ladder endpoint) on both sides; commit alpha 0.5, cap 0.05; internalisation 0.25 kept.
export TN_CS4_CARN="reverse_noiser_arch=stats cycle_rev_loss_mode=stats cycle_rev_stats_cov_weight=1.0 reverse_noiser_lr=1e-3 reverse_noiser_preserve_moments=false forward_noiser_train_source=ladder_endpoint forward_noiser_rollout2_source=ladder_endpoint forward_noiser_rollout2_seed_gap=1 reverse_noiser_commit_alpha=0.5 reverse_noiser_commit_max_relative_shift=0.05 reverse_noiser_internalize_post_commit_target=true"
export TN_CS4_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_w4_carnv2stats_branch200_gbs16_dec08
export TN_CS4_EXTRA="$TN_G2_GANON gan_lr=2e-4 ladd_pixel_input_filter=dcstd_grad_bp64 ladd_pixel_multiscale=3 pix_gen_query_tiles=true gan_field_latent_project=mean_scale gan_field_rms_cap=5e-4 pix_fake_select_mode=random_chunk gan_disc_start_step=200 pix_gen_start_delay=20 gan_warmup_steps=30 pix_gan_weight=0.07 $TN_CS4_CARN"
export TN_CS4_SMOKE_EXTRA="$TN_G2_GANON gan_lr=2e-4 ladd_pixel_input_filter=dcstd_grad_bp64 ladd_pixel_multiscale=3 pix_gen_query_tiles=true gan_field_latent_project=mean_scale gan_field_rms_cap=5e-4 pix_fake_select_mode=random_chunk gan_disc_start_step=0 pix_gen_start_delay=2 gan_warmup_steps=0 pix_gan_weight=0.07 $TN_CS4_CARN reverse_noiser_commit_start_step=0 reverse_noiser_commit_ramp_steps=1"

# Dec-08 CS5 (user: "Full power CARN, L2 absorption, and we basically cut it off when the difference starts getting too large";
#   "3 chunk vs 1 chunk"; "Only stronger changes"; CARN at training, not at generation):
#   - CARN = full-spatial conv F/G (ForwardNoiser architecture), warm-started from the trained GAN-on stationary s200 F/G
#     (analysis/ckpt/carn_cw_{F,G}_s200.pt, extracted from carn_ganon_base_stat_s200.pt), forced over an inert resumed CARN
#     only when resuming from the staged parent symlink.
#   - pairs = 3-real-chunk entry (rollout1) vs 1-real-chunk entry (rollout2, seed gap 2), finished chunks on both sides;
#     rollout2 extended 24 chunks deeper so pairs / the cutoff reach far into the ride.
#   - per-ride depth CUTOFF: D = ||x - rollout2|| / ||x|| at each commit; CARN (commit correction, its pairs, the
#     internalisation pull) only while D < cutoff, switched off for the rest of the ride at the first chunk >= cutoff.
#   - full dose at commit (alpha 1, no relative-shift cap, no moment preservation).
#   - internalisation (absorption) = L2 to the literal post-CARN commit, masked to open chunks; weight set so the pull at
#     the typical correction size matches the old L1 0.25 (calibrated in the smoke).
#   - generation / evaluation: CARN off.
CKD_CS5=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/ckpt
export TN_CS5_CUTOFF=${TN_CS5_CUTOFF:-0.6}
export TN_CS5_INTW=${TN_CS5_INTW:-2.5}
export TN_CS5_CARN="rollout_frame_locked_noise=true forward_noiser_train_source=ladder_endpoint forward_noiser_rollout2_source=ladder_endpoint forward_noiser_rollout2_seed_gap=2 forward_noiser_rollout2_extra_chunks=24 reverse_noiser_preserve_moments=false reverse_noiser_commit_alpha=1.0 reverse_noiser_commit_max_relative_shift=0.0 reverse_noiser_commit_gap_cutoff=$TN_CS5_CUTOFF reverse_noiser_internalize_post_commit_target=true reverse_noiser_internalize_loss_type=l2 reverse_noiser_internalize_weight=$TN_CS5_INTW reverse_noiser_init_path=$CKD_CS5/carn_cw_G_s200.pt forward_noiser_init_path=$CKD_CS5/carn_cw_F_s200.pt reverse_noiser_init_force=true"
export TN_CS5_GAN4X="$TN_G2_GANON gan_lr=2e-4 ladd_pixel_input_filter=dcstd_grad_bp64 ladd_pixel_multiscale=3 pix_gen_query_tiles=true gan_field_latent_project=mean_scale gan_field_rms_cap=5e-4 pix_fake_select_mode=random_chunk pix_gan_weight=0.07"
export TN_CS5_SMOKE_EXTRA="$TN_CS5_GAN4X gan_disc_start_step=0 pix_gen_start_delay=2 gan_warmup_steps=0 $TN_CS5_CARN reverse_noiser_commit_start_step=0 reverse_noiser_commit_ramp_steps=0"
# P1 (held job 9151451, paper model s1000 -> s1200) repointed to CS5: GAN 4x from 1000 (+20 delay, 30-step ramp) + CARN CS5.
export TN_P1_EXTRA="$TN_CS5_GAN4X gan_disc_start_step=1000 pix_gen_start_delay=20 gan_warmup_steps=30 $TN_CS5_CARN"
# Dec-08 CS5B (user: "try A and B", "F is better than G"): CS5 with the commit correction / absorption target from the
#   FORWARD noiser's first-order inverse, x - (F(x, L+2) - x), instead of G. Same cutoff, shared noise, L2 absorption.
export TN_CS5B_CARN="$TN_CS5_CARN reverse_noiser_correction_source=f_inverse"
export TN_CS5B_SMOKE_EXTRA="$TN_CS5_GAN4X gan_disc_start_step=0 pix_gen_start_delay=2 gan_warmup_steps=0 $TN_CS5B_CARN reverse_noiser_commit_start_step=0 reverse_noiser_commit_ramp_steps=0"
# P1 (held 9151451) -> CS5B on the paper model s1000 -> s1200.
export TN_P1_EXTRA="$TN_CS5_GAN4X gan_disc_start_step=1000 pix_gen_start_delay=20 gan_warmup_steps=30 $TN_CS5B_CARN"
# Dec-08: the held smoke j9171423 was submitted with GAN_SMOKE_ARM=CS5 -> point the CS5 smoke at variant B (F-inverse).
export TN_CS5_SMOKE_EXTRA="$TN_CS5B_SMOKE_EXTRA"
# Dec-08 CG1B (user: "the control needs to be the GAN 1x run ... that is what CARN needs to go on top of"):
#   EXACTLY G3 (GAN 1x fixed, branch 200 -> 400 from the August no_gan stationary s200 parent, compare vs roll400_g3)
#   with the CARN-inert flag removed and CARN variant B added (shared noise, 3-vs-1 pairs, per-ride cutoff, F-inverse
#   correction at commit, L2 absorption, CW F/G warm start). Evaluated with CARN off.
export TN_G3_FIX_CARNLIVE="gan_lr=2e-4 ladd_pixel_input_filter=dcstd_grad_bp64 ladd_pixel_multiscale=3 pix_gen_query_tiles=true gan_field_latent_project=mean_scale gan_field_rms_cap=5e-4 pix_fake_select_mode=random_chunk"
export TN_CG1B_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnB_cut_branch200_gbs16_dec08
export TN_CG1B_EXTRA="$TN_G2_GANON $TN_G3_FIX_CARNLIVE gan_disc_start_step=200 pix_gen_start_delay=20 gan_warmup_steps=30 $TN_CS5B_CARN"
# smoke for it (the held/released smoke j9171423 reads TN_CS5_SMOKE_EXTRA): GAN 1x + CARN B, everything from step 0
export TN_CS5_SMOKE_EXTRA="$TN_G2_GANON $TN_G3_FIX_CARNLIVE gan_disc_start_step=0 pix_gen_start_delay=2 gan_warmup_steps=0 $TN_CS5B_CARN reverse_noiser_commit_start_step=0 reverse_noiser_commit_ramp_steps=0"
# Dec-08 CG1A (user: "go for the recommended on option a"): G3 (GAN 1x) + CARN variant A = F-noised context at commit
#   on half the steps (all-or-none per ride row, p=0.5), only while the ride is below the 3-vs-1 cutoff; DMD teacher
#   scores the raw chunks against real context; GAN/aux read the raw chunk; no absorption; F/G pairs from un-noised rows
#   only. Shared noise for both rollouts, CW F/G warm start. Evaluated with CARN off vs G3.
export TN_CG1A_CARN="${TN_CS5_CARN/reverse_noiser_internalize_weight=$TN_CS5_INTW/reverse_noiser_internalize_weight=0.0} reverse_noiser_correction_source=f_forward carn_fnoise_prob=0.5"
export TN_CG1A_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA_fnoise_cut_branch200_gbs16_dec08
export TN_CG1A_EXTRA="$TN_G2_GANON $TN_G3_FIX_CARNLIVE gan_disc_start_step=200 pix_gen_start_delay=20 gan_warmup_steps=30 $TN_CG1A_CARN"
export TN_CG1A_SMOKE_EXTRA="$TN_G2_GANON $TN_G3_FIX_CARNLIVE gan_disc_start_step=0 pix_gen_start_delay=2 gan_warmup_steps=0 $TN_CG1A_CARN reverse_noiser_commit_start_step=0 reverse_noiser_commit_ramp_steps=0"
# Dec-08 ~13:40Z: cutoff rule -> "rise" (cut when the 3-vs-1 difference rises to 1.5x the ride's running minimum; the
#   difference starts high at entry, falls to a minimum around chunks 10-16, then grows as the videos separate: j9170917,
#   j9172086), plus early F/G pairs (seed + context chunks up to chunk 9) every step.
export TN_CS5_CARN="$TN_CS5_CARN reverse_noiser_commit_gap_rule=rise reverse_noiser_commit_gap_rise=1.5 carn_early_pairs_max_chunk=9"
export TN_CS5B_CARN="$TN_CS5_CARN reverse_noiser_correction_source=f_inverse"
export TN_CG1B_EXTRA="$TN_G2_GANON $TN_G3_FIX_CARNLIVE gan_disc_start_step=200 pix_gen_start_delay=20 gan_warmup_steps=30 $TN_CS5B_CARN"
export TN_CS5_SMOKE_EXTRA="$TN_G2_GANON $TN_G3_FIX_CARNLIVE gan_disc_start_step=0 pix_gen_start_delay=2 gan_warmup_steps=0 $TN_CS5B_CARN reverse_noiser_commit_start_step=0 reverse_noiser_commit_ramp_steps=0"
# A2 (user's version): the 3 real seed chunks given as context run through F with p=0.5 per step and ride; A2.2 rolls a
#   second 0.5 for a second F application (more intense causal noise). No commit correction, no absorption.
export TN_A2_CARN="${TN_CS5_CARN/reverse_noiser_internalize_weight=$TN_CS5_INTW/reverse_noiser_internalize_weight=0.0} reverse_noiser_correction_source=seed_fnoise carn_fnoise_prob=0.5"
# CG1A (held 9171974) is repointed to A2.1; CG1A22 = A2.2.
export TN_CG1A_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA21_seedF_branch200_gbs16_dec08
export TN_CG1A_EXTRA="$TN_G2_GANON $TN_G3_FIX_CARNLIVE gan_disc_start_step=200 pix_gen_start_delay=20 gan_warmup_steps=30 $TN_A2_CARN carn_fnoise_double_prob=0.0"
export TN_CG1A22_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA22_seedFF_branch200_gbs16_dec08
export TN_CG1A22_EXTRA="$TN_G2_GANON $TN_G3_FIX_CARNLIVE gan_disc_start_step=200 pix_gen_start_delay=20 gan_warmup_steps=30 $TN_A2_CARN carn_fnoise_double_prob=0.5"
export TN_CG1A22_SMOKE_EXTRA="$TN_G2_GANON $TN_G3_FIX_CARNLIVE gan_disc_start_step=0 pix_gen_start_delay=2 gan_warmup_steps=0 $TN_A2_CARN carn_fnoise_double_prob=0.5 reverse_noiser_commit_start_step=0 reverse_noiser_commit_ramp_steps=0"
# Dec-08 ~14:30Z cutoff (user): "the cutoff has to be the minimum"; for A2 (nothing applied at commit) the minimum is found
#   after the step's rollout ("global_min"); for B / A1 (online, applied at commit) the minimum is confirmed with patience 4.
#   Measure: coarse (15x15-pooled latents, ~120 px blocks) with a causal 3-chunk mean (j9173382: raw D bottoms out at chunk
#   3-4 on ~45% of rides from fine-texture noise; coarse+smoothed puts the cut at quartiles 7/10/14, median minimum 14-16).
export TN_CUT_MEAS="reverse_noiser_commit_gap_measure=coarse reverse_noiser_commit_gap_smooth=3"
export TN_CG1A_EXTRA="$TN_CG1A_EXTRA reverse_noiser_commit_gap_rule=global_min $TN_CUT_MEAS"
export TN_CG1A22_EXTRA="$TN_CG1A22_EXTRA reverse_noiser_commit_gap_rule=global_min $TN_CUT_MEAS"
export TN_CG1A22_SMOKE_EXTRA="$TN_CG1A22_SMOKE_EXTRA reverse_noiser_commit_gap_rule=global_min $TN_CUT_MEAS"
export TN_CG1B_EXTRA="$TN_CG1B_EXTRA reverse_noiser_commit_gap_rule=min_patience reverse_noiser_commit_gap_patience=4 $TN_CUT_MEAS"
export TN_CS5_SMOKE_EXTRA="$TN_CS5_SMOKE_EXTRA reverse_noiser_commit_gap_rule=min_patience reverse_noiser_commit_gap_patience=4 $TN_CUT_MEAS"
for _v in TN_CG1A_EXTRA TN_CG1A22_EXTRA TN_CG1A22_SMOKE_EXTRA TN_CG1B_EXTRA TN_CS5_SMOKE_EXTRA; do
  export $_v="${!_v//reverse_noiser_commit_gap_rule=rise /}"
done
# Dec-08 ~14:45Z (user: "CARN F and G loss need to be weighed by how off they are"): smoke logs showed F moving 0.010-0.015
#   vs a 0.25-0.37 pair gap and G's error ~= the gap (both ~identity) under L1 / distribution losses. Paired terms -> MSE:
#   F pair term L2 at weight 1.0 (was L1 0.25), G recon and cycle L2 (was L1).
export TN_FG_MSE="forward_noiser_pair_loss_type=l2 forward_noiser_pair_loss_weight=1.0 cycle_recon_loss_type=l2"
for _v in TN_CG1A_EXTRA TN_CG1A22_EXTRA TN_CG1A22_SMOKE_EXTRA TN_CG1B_EXTRA TN_CS5_SMOKE_EXTRA; do
  export $_v="${!_v} $TN_FG_MSE"
done
# Dec-08 ~15:30Z B moving window (user: "restart B with ... the moving window idea"): each step's depth is centred so the
#   trained window (chunks D+3..D+9) starts 5 chunks before the median of the last 16 rides' CARN cut chunks (+-2 jitter,
#   clamped to [4, curriculum max]); the window follows the cutoff as it moves deeper, so B's absorption can engage.
export TN_CG1B_EXTRA="$TN_CG1B_EXTRA rolling_depth_follow_cutoff=true rolling_depth_follow_window=16 rolling_depth_follow_lead=5 rolling_depth_follow_jitter=2"
# Dec-08 ~15:50Z memory cap on CARN F/G training (A2.2 OOM'd mid-run with ~15 pairs): <= 8 pairs per step (seed pairs kept).
export TN_CG1B_EXTRA="$TN_CG1B_EXTRA carn_fn_max_pairs=8"
# Dec-08 ~16:30Z A3 (user: "A2.1 and A2.2 need to change to A3.1 and A3.2 - one of them is just A2.1 but coarse grain, and the
#   other one is like A2.1 but has shift and zoom and content difference awareness"). A2.x blurred the generator: per-pixel
#   MSE on pose/zoom-misaligned pairs taught F to blur, and A2 fed F(seed) to the generator. Base = A2.1 (seed through F,
#   p=0.5, single application; global-min cutoff on the coarse smoothed measure; MSE F/G) + 8-pair cap.
export TN_A3_BASE="$TN_CG1A_EXTRA carn_fn_max_pairs=8"
export TN_CG1A31_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA31_coarse_branch200_gbs16_dec08
export TN_CG1A31_EXTRA="$TN_A3_BASE carn_fg_mode=coarse"
export TN_CG1A32_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA32_aligned_branch200_gbs16_dec08
export TN_CG1A32_EXTRA="$TN_A3_BASE carn_fg_mode=aligned carn_align_reject=${TN_A32_REJECT:-0.6}"
export TN_CG1A31_SMOKE_EXTRA="${TN_CG1A22_SMOKE_EXTRA/carn_fnoise_double_prob=0.5/carn_fnoise_double_prob=0.0} carn_fn_max_pairs=8 carn_fg_mode=coarse"
export TN_CG1A32_SMOKE_EXTRA="${TN_CG1A22_SMOKE_EXTRA/carn_fnoise_double_prob=0.5/carn_fnoise_double_prob=0.0} carn_fn_max_pairs=8 carn_fg_mode=aligned carn_align_reject=${TN_A32_REJECT:-0.6}"
# B: coarse F/G too (its F-inverse commit correction with a blurring F = unsharp-mask sharpening of the history every commit,
#   the likely cause of the earlier B blow-up).
export TN_CG1B_EXTRA="$TN_CG1B_EXTRA carn_fg_mode=coarse"
# Dec-08 ~17:00Z (user: content rejection should be the same as the cutoff): the cutoff (per-ride minimum of the coarse,
#   3-chunk-smoothed 3-vs-1 difference) already removes every pair after the rollouts start to separate in content, so A3.2
#   drops its extra per-pair aligned-residual threshold (0.6 was a guess calibrated on GAN-4x eval pairs). Alignment stays.
export TN_CG1A32_EXTRA="${TN_CG1A32_EXTRA/carn_align_reject=0.6/carn_align_reject=99}"
export TN_CG1A32_SMOKE_EXTRA="${TN_CG1A32_SMOKE_EXTRA/carn_align_reject=0.6/carn_align_reject=99}"
# Dec-08 A3.2 relaunch (user: "For 3.2 just get rid of the cutoff ... just let it be unprotected"): the cutoff machinery
# stays built (it carries the seed F-noise coins and early seed pairs) but never fires: absolute rule, threshold 1e6
# (D is ~0-1.6). Plus the carn_align bf16 valid-mask fix (model/carn_align.py, not part of srcmd5).
export TN_CG1A32_EXTRA="$TN_CG1A32_EXTRA reverse_noiser_commit_gap_rule=abs reverse_noiser_commit_gap_cutoff=1000000"
# Dec-08 ~20:30Z A4 (user: "for the next two runs, I need protection put in ... one run with A3.2 improved, and another
#   with A3.2 + G (but no G during generation)"; "Put F wherever you want, I authorise you to make it better").
#   A4.1 = A3.2 (aligned F/G, MSE, 8-pair cap, GAN 1x, branch 200 -> 400) with:
#   - F everywhere on the noised rides: variant A (f_forward) on half the rides, every committed chunk goes into the KV
#     memory as F(chunk) for the WHOLE ride (carn_fnoise_through_cut), plus the 3 real seed chunks through F
#     (carn_fnoise_seed); the DMD teacher, GAN and aux losses still read the raw chunk; full dose from step 200 (no ramp).
#   - protection (guard): per-chunk aligned residual between the 3-in rollout and the 1-in reference (zoom + shift removed);
#     a ride is closed (sticky) at the first chunk above 0.55 (calibrated on the 6 eye-marked rides: never later than the
#     visual collapse onset, j guard_calib_dec08.json); closed chunks give no F/G pairs and no absorption. Per-pair
#     aligned rejection at the same 0.55.
#   - depth drawn from a step-seeded generator (A4.1 and A4.2 see the same depth sequence); a full checkpoint at 100/200/300/400.
#   A4.2 = A4.1 + the generator pulled (L2, weight 2.5 as B) toward G(raw chunk) on the clean, open chunks only;
#   G is never applied to what is generated or committed.
export TN_A4_GUARD="reverse_noiser_commit_gap_rule=abs reverse_noiser_commit_gap_measure=aligned reverse_noiser_commit_gap_smooth=1 reverse_noiser_commit_gap_cutoff=${TN_A4_THR:-0.55} carn_align_reject=${TN_A4_THR:-0.55}"
export TN_A4_F="reverse_noiser_correction_source=f_forward carn_fnoise_prob=0.5 carn_fnoise_double_prob=0.0 carn_fnoise_through_cut=true carn_fnoise_seed=true reverse_noiser_commit_ramp_steps=0"
export TN_A4_MISC="rolling_depth_step_seeded=true checkpoint_interval=100"
export TN_CG1A41_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA41_Fall_guard_branch200_gbs16_dec08
export TN_CG1A41_EXTRA="$TN_A3_BASE carn_fg_mode=aligned $TN_A4_F $TN_A4_GUARD $TN_A4_MISC reverse_noiser_internalize_weight=0.0"
export TN_CG1A42_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA42_Fall_guard_Gpull_branch200_gbs16_dec08
export TN_CG1A42_EXTRA="$TN_A3_BASE carn_fg_mode=aligned $TN_A4_F $TN_A4_GUARD $TN_A4_MISC reverse_noiser_internalize_weight=${TN_CS5_INTW} reverse_noiser_internalize_target=g reverse_noiser_internalize_post_commit_target=true reverse_noiser_internalize_loss_type=l2"
export TN_CG1A41_SMOKE_EXTRA="${TN_CG1A32_SMOKE_EXTRA} $TN_A4_F $TN_A4_GUARD reverse_noiser_internalize_weight=0.0 rolling_depth_step_seeded=true"
export TN_CG1A42_SMOKE_EXTRA="${TN_CG1A32_SMOKE_EXTRA} $TN_A4_F $TN_A4_GUARD rolling_depth_step_seeded=true reverse_noiser_internalize_weight=${TN_CS5_INTW} reverse_noiser_internalize_target=g reverse_noiser_internalize_post_commit_target=true reverse_noiser_internalize_loss_type=l2"
# Dec-08 ~20:30Z A4.2 held at launch: the warm-started G's target kept only 0.76-0.79 of the fine texture (pulling toward it
#   would teach blur). Fix: G's change is 7x7 box-smoothed before forming the target (texture ratio ~1.00, colour/contrast kept).
export TN_CG1A42_EXTRA="$TN_CG1A42_EXTRA reverse_noiser_internalize_g_smooth=7"
export TN_CG1A42_SMOKE_EXTRA="$TN_CG1A42_SMOKE_EXTRA reverse_noiser_internalize_g_smooth=7"
# Dec-08 ~23:55Z A5 (user: "bump up F early, tone down F late"): A4.1 (F on half the rides through the whole ride, aligned F/G,
#   guard 0.55, no pull) with a depth schedule for F: the 3 seed chunks and generated chunks up to CARN level 8 get F three
#   times in succession (L+2, L+4, L+6: as drifted as a ride is much later, while the rollout is still healthy); deeper
#   chunks get one application at half strength (they are already self-drifted).
export TN_CG1A51_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA51_Fearly3_late05_branch200_gbs16_dec08
export TN_CG1A51_EXTRA="$TN_CG1A41_EXTRA carn_fnoise_early_reps=3 carn_fnoise_early_level=8 carn_fnoise_late_scale=0.5 carn_fnoise_seed_reps=3"
export TN_CG1A51_SMOKE_EXTRA="$TN_CG1A41_SMOKE_EXTRA carn_fnoise_early_reps=3 carn_fnoise_early_level=8 carn_fnoise_late_scale=0.5 carn_fnoise_seed_reps=3"
# Dec-09 1-node, 1000-step runs (user: "use one node to run the control for 12 hours (1000 steps, start it at the same
#   stationary that we start at now) and ... run 4.1 on one node for 12 hours / 1000 steps"): same step-200 stationary
#   parent, normal depth curriculum (+3 every 100 steps from 10), stop at step 1200, 1 node = 4 GPUs (global batch 4).
#   Control G3N1 = G3 (GAN 1x, CARN inert) + the step-seeded depth draw so it sees the same depths as A4.1.
export TN_G3N1_DARM=phase3_rolling_definitive_1n_no_gan_ganfix_ms3_branch200_gbs4_s1200_dec09
export TN_G3N1_EXTRA="$TN_G3_EXTRA rolling_depth_step_seeded=true"
export TN_CG1A41N1_DARM=phase3_rolling_definitive_1n_no_gan_ganfix_ms3_carnA41_Fall_guard_branch200_gbs4_s1200_dec09
export TN_CG1A41N1_EXTRA="$TN_CG1A41_EXTRA"
export TN_CG1A51N1_DARM=phase3_rolling_definitive_1n_no_gan_ganfix_ms3_carnA51_Fearly3_late05_branch200_gbs4_s1200_dec09
export TN_CG1A51N1_EXTRA="$TN_CG1A51_EXTRA"
# Dec-09 4-node continuation (user: "ok do that"): G3 and A4.1 resumed from their OWN 4-node step-400 checkpoints, to
#   step 1000 (the paper's rolling length), normal depth curriculum (step-based, so it resumes at cap 16), both with the
#   step-seeded depth draw from 400 on (identical depths). Go / no-go evals at 600 and 800. A4.1's resume must keep its
#   own trained F/G: reverse_noiser_init_force=false (else the run-dir parent symlink would re-warm-start F/G from CW s200).
export TN_G3C4_PARENT_DARM=$TN_G3_DARM
export TN_G3C4_PARENT_JOB=9138552
export TN_G3C4_PARENT_CK=$DMD_CODE/logs/dmd10k_${TN_G3_DARM}/dmd10k_${TN_G3_DARM}_j9138552/phase1_step0000400.pt
export TN_G3C4_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_cont400_gbs16_s1000_dec09
export TN_G3C4_EXTRA="$TN_G3_EXTRA rolling_depth_step_seeded=true"
export TN_CG1A41C4_PARENT_DARM=$TN_CG1A41_DARM
export TN_CG1A41C4_PARENT_JOB=9187032
export TN_CG1A41C4_PARENT_CK=$DMD_CODE/logs/dmd10k_${TN_CG1A41_DARM}/dmd10k_${TN_CG1A41_DARM}_j9187032/phase1_step0000400.pt
export TN_CG1A41C4_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA41_Fall_guard_cont400_gbs16_s1000_dec09
export TN_CG1A41C4_EXTRA="$TN_CG1A41_EXTRA reverse_noiser_init_force=false"
# Dec-09 disk (93% full): the A4.1 continuation saves every 200 steps like its control (A4 base had checkpoint_interval=100).
export TN_CG1A41C4_EXTRA="$TN_CG1A41C4_EXTRA checkpoint_interval=200"
# Dec-09 noise ablation (user: "start the one where we do gan + normal noise instead of carn noise"): A4.1 exactly
#   (GAN 1x, f_forward on half the rides through the whole ride + seed, aligned F/G still trained, guard) but the context
#   corruption is i.i.d. Gaussian of relative norm 0.08 (= measured size of A4.1's F change) instead of F. Same path as
#   A4.1: step-200 stationary parent -> step 1000, 4 nodes, step-seeded depth.
export TN_CG1A4G_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_gaussnoise08_guard_branch200_gbs16_s1000_dec09
export TN_CG1A4G_EXTRA="$TN_CG1A41_EXTRA carn_fnoise_kind=gauss carn_fnoise_gauss_rel=0.08 checkpoint_interval=200"
# Dec-09 (user: "Run these (control and 4.1) until step 1200 ... Do not raise the cap from 1000 to 1200"): continue G3C4
#   and CG1A41C4 from their own step-1000 checkpoints to step 1200 with the depth cap frozen at its step-1000 value (34).
export TN_G3C5_PARENT_DARM=$TN_G3C4_DARM; export TN_G3C5_PARENT_JOB=9196688
export TN_G3C5_PARENT_CK=$DMD_CODE/logs/dmd10k_${TN_G3C4_DARM}/dmd10k_${TN_G3C4_DARM}_j9196688/phase1_step0001000.pt
export TN_G3C5_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_cont1000_cap34_gbs16_s1200_dec09
export TN_G3C5_EXTRA="$TN_G3C4_EXTRA rolling_window_curriculum_cap=34"
export TN_CG1A41C5_PARENT_DARM=$TN_CG1A41C4_DARM; export TN_CG1A41C5_PARENT_JOB=9196689
export TN_CG1A41C5_PARENT_CK=$DMD_CODE/logs/dmd10k_${TN_CG1A41C4_DARM}/dmd10k_${TN_CG1A41C4_DARM}_j9196689/phase1_step0001000.pt
export TN_CG1A41C5_DARM=phase3_rolling_definitive_4n_no_gan_ganfix_ms3_carnA41_Fall_guard_cont1000_cap34_gbs16_s1200_dec09
export TN_CG1A41C5_EXTRA="$TN_CG1A41C4_EXTRA rolling_window_curriculum_cap=34"
# Dec-09 A5.1 (user): F as one-chunk events. Noised rows (carn_fnoise_prob 0.5; the other rows stay clean and supply F's
# 3-vs-1-entry pairs) get F on each committed chunk with probability 0.2, and on the LAST real seed chunk only (also 0.2).
# Everything else = A4.1 (aligned F/G, guard 0.55, through-cut, step-seeded depth). Two GAN strengths: x2 / x4.
export TN_A51_F="reverse_noiser_correction_source=f_forward carn_fnoise_prob=0.5 carn_fnoise_double_prob=0.0 carn_fnoise_through_cut=true carn_fnoise_seed=true carn_fnoise_seed_last=true carn_fnoise_chunk_prob=0.2 reverse_noiser_commit_ramp_steps=0"
export TN_CG1A51G2_DARM=phase3_rolling_definitive_4n_ganx2_ms3_carnA51_chunkF02_seedlast_guard_branch200_gbs16_s1000_dec09
export TN_CG1A51G2_EXTRA="$TN_A3_BASE carn_fg_mode=aligned $TN_A51_F $TN_A4_GUARD $TN_A4_MISC reverse_noiser_internalize_weight=0.0 checkpoint_interval=200 pix_gan_weight=0.035"
export TN_CG1A51G4_DARM=phase3_rolling_definitive_4n_ganx4_ms3_carnA51_chunkF02_seedlast_guard_branch200_gbs16_s1000_dec09
export TN_CG1A51G4_EXTRA="$TN_A3_BASE carn_fg_mode=aligned $TN_A51_F $TN_A4_GUARD $TN_A4_MISC reverse_noiser_internalize_weight=0.0 checkpoint_interval=200 pix_gan_weight=0.07"
# Dec-10 A6 (user: action following lost; critic was FROZEN and is being gamed -> make it ONLINE, paper-1 style):
#   online critic (CoTracker3 teacher z on the committed chunk each step, 2 critic updates/step, z-loss 0.5, lr 3e-4),
#   generator guidance 0.3 ramped over 50 steps (paper 1), critic told t=0 for the clean commit surface, GAN 0.1
#   (user), every-step gradient telemetry (GAN vs DMD vs action at a shared parameter + the commit surface).
export TN_A6_CRIT="action_critic_freeze=false action_teacher_mode=all critic_updates_per_step=2 action_critic_z_loss_weight=0.5 critic_lr=3e-4 generator_action_z_guidance_weight=0.3 z_guidance_warmup_steps=50 action_critic_t_from_surface=true cotracker_source_dir=/scratch/u6ye/as1748.u6ye/torch_home/hub/facebookresearch_co-tracker_main cotracker_checkpoint_path=/scratch/u6ye/as1748.u6ye/torch_home/hub/checkpoints/scaled_offline.pth"
export TN_A6SMK_DARM=phase3_rolling_definitive_4n_gan01_ms3_carnA51_onlinecritic_SMOKE_branch200_gbs16_dec10
# + action-aware pixel GAN (user: "make the gan action aware as well"): disc conditioned on the command tokens, and real
#   windows scored under another window's command count as fake (mismatch term) so the disc cannot ignore the command.
export TN_A6_GANACT="ladd_use_action_cond=true ladd_action_mismatch_weight=0.5"
export TN_A6SMK_EXTRA="$TN_A3_BASE carn_fg_mode=aligned $TN_A51_F $TN_A4_GUARD $TN_A4_MISC reverse_noiser_internalize_weight=0.0 pix_gan_weight=0.1 $TN_A6_CRIT $TN_A6_GANACT interaction_grad_telemetry_every=1 checkpoint_interval=20"
# Dec-10 A6 RUN: = A6SMK recipe (online critic, action-aware GAN, GAN 0.1, A5.1 CARN) from the s200 stationary parent to
#   step 1000; interaction telemetry every 5 steps (audit while it trains: GAN ramps to full strength by ~step 520), ckpt/200.
export TN_A6_DARM=phase3_rolling_definitive_4n_gan01_ms3_carnA51_onlinecritic_actgan_branch200_gbs16_dec10
export TN_A6_EXTRA="$TN_A3_BASE carn_fg_mode=aligned $TN_A51_F $TN_A4_GUARD $TN_A4_MISC reverse_noiser_internalize_weight=0.0 pix_gan_weight=0.1 $TN_A6_CRIT $TN_A6_GANACT interaction_grad_telemetry_every=5 checkpoint_interval=200"
# Dec-10 A6B: A6 lost reversing again by s600 (B/BL/BR 11/6/7 after 23/78/29 at s400) while the action gradient stayed
#   ~1/8 of the GAN gradient at the shared parameter (A6 audit s256-650: GAN/DMD median ~0.06, action/DMD ~0.0075; ratio
#   8.7/8.4/8.7/6.8 per 100-step block). Guidance raised 0.3 -> 2.5 (= 0.3 x 8.3) so the action and GAN gradients are equal
#   in size. Everything else identical to A6; from the s200 stationary parent.
export TN_A6B_DARM=phase3_rolling_definitive_4n_gan01_ms3_carnA51_onlinecritic_g25_actgan_branch200_gbs16_dec10
export TN_A6B_EXTRA="$TN_A6_EXTRA generator_action_z_guidance_weight=2.5"
# Dec-10 PROBE (investigation, no training: every lr = 0): which loss loses the actions, early vs late in the rollout.
#   Parent = A6 step 600 (actions lost). Depth cycles 2/6/12/24/40 chunks, command alternates back/forward; per step and
#   rank, "[PROBE] {json}" gives the motion of raw / post-CARN / teacher x0 / fake x0 and each loss's push on the motion.
export TN_PRB_DARM=phase3_rolling_definitive_1n_PROBE2_lossmotion_A6s600_dec10
export TN_PRB_PARENT_DARM=$TN_A6_DARM
export TN_PRB_PARENT_JOB=9217066
export TN_PRB_PARENT_CK=$DMD_CODE/logs/dmd10k_${TN_A6_DARM}/dmd10k_${TN_A6_DARM}_j9217066/phase1_step0000600.pt
export TN_PRB_EXTRA="$TN_A6_EXTRA probe_loss_motion=true probe_depths=2x6x12x24x40 probe_dmd_ts=900x600x300 interaction_grad_telemetry_every=1 dfake_gen_update_ratio=1 gan_grad_telemetry_every=1 lr=0.0 gan_lr=0.0 critic_lr=0.0 max_steps=660 checkpoint_interval=999999 sample_interval=999999"
# Dec-10 PROBE v4 (1 node each, lr = 0): CURRENT teacher query vs DESIGNED (v14e-faithful) query, both with the paired
#   throttle-flip teacher readout. Depths 2/12/40, DMD t 900/600, command back/forward, every step a generator step.
export TN_PRB4_COMMON="probe_loss_motion=true probe_flip_enabled=true probe_depths=2x12x40 probe_dmd_ts=900x600 interaction_grad_telemetry_every=1 dfake_gen_update_ratio=1 gan_grad_telemetry_every=1 lr=0.0 gan_lr=0.0 critic_lr=0.0 max_steps=624 checkpoint_interval=999999 sample_interval=999999"
export TN_PRBC_DARM=phase3_rolling_definitive_1n_PROBE4cur_A6s600_dec10
export TN_PRBC_EXTRA="$TN_A6_EXTRA $TN_PRB4_COMMON"
export TN_PRBD_DARM=phase3_rolling_definitive_1n_PROBE4des_A6s600_dec10
export TN_PRBD_EXTRA="$TN_A6_EXTRA $TN_PRB4_COMMON scorer_tf_causal_mask=true scorer_teacher_action_proj=true dmd_42f_fix_clean_counterpart=true"

# ======================================================================================================================
# 2026-12-10 AS-DESIGNED recipe (docs/PAPER2_REVIEW_1012.md FINAL PLAN), built from scratch, NOT layered on A3/A5/A6.
# Teacher: v14e block-causal TF mask, clean context = the student's raw committed chunks, v14e's own command layers
# (all unconditional in code). Critic: frozen v14e, 8-D, guidance 0.3 on the committed x0 AND the exit-step x0, each
# with its scheduler t, from step 0. GAN: minimal R3GAN (VGG orderless head, relativistic + exact R1/R2, real VAE
# decoder at full frame, no surrogate/cap/projection/augmentation). CARN A5.1 with fixes: F from scratch, aligned MSE +
# cycle through a stronger multi-scale G, no feature term, no guard (pair filter only), F at every depth.
# ======================================================================================================================
export TN_AD_GAN="gan_enabled=false pixel_gan_minimal=true pixel_gan_weight=0.3 pixel_gan_start_step=0 pixel_gan_g_delay=0 pixel_gan_g_ramp=20 pixel_gan_region=half pixel_gan_crop_hw=[240,416] pixel_gan_crops_per_image=1 pixel_gan_gamma=3 pixel_gan_vgg_taps=[relu1_2,relu2_2,relu3_3,relu4_3] pixel_gan_stat_proj=64 pixel_gan_stat_hidden=256 pixel_gan_patch_taps=[relu3_3,relu4_3] pixel_gan_patch_dim=256 pixel_gan_d_steps=5 pixel_gan_d_all_frames=true pixel_gan_frames_per_clip=5 gan_lr=2e-4 pix_gan_weight=0.0 surrogate_decoder_shaped_enabled=false ladd_use_action_cond=false ladd_action_mismatch_weight=0.0 ladd_gt_vs_fake_enabled=false ladd_fake_sample_source=commit gan_carn_commit_align_enabled=true gan_carn_commit_straight_through=true pix_finish_grad_enabled=true gen_aux_losses_x0_source=commit"
export TN_AD_CRIT="action_critic_aux_enabled=true action_critic_freeze=true action_teacher_mode=off generator_action_z_guidance_weight=3.0 critic_v14e_8d=true"
export TN_AD_CARN="forward_noiser_enabled=true reverse_noiser_commit_start_step=0 forward_noiser_train_source=ladder_endpoint forward_noiser_rollout2_source=ladder_endpoint forward_noiser_rollout2_seed_gap=2 forward_noiser_rollout2_extra_chunks=24 rollout_frame_locked_noise=true reverse_noiser_correction_source=f_forward carn_fnoise_prob=0.5 carn_fnoise_double_prob=0.0 carn_fnoise_through_cut=true carn_fnoise_seed=true carn_fnoise_seed_last=true carn_fnoise_chunk_prob=0.2 reverse_noiser_commit_ramp_steps=0 reverse_noiser_commit_alpha=1.0 reverse_noiser_commit_max_relative_shift=0.0 reverse_noiser_preserve_moments=false reverse_noiser_internalize_weight=0.0 carn_fg_mode=aligned carn_align_reject=0.55 reverse_noiser_commit_gap_rule=abs reverse_noiser_commit_gap_measure=raw reverse_noiser_commit_gap_smooth=1 reverse_noiser_commit_gap_cutoff=1e9 forward_noiser_pair_loss_type=l2 forward_noiser_pair_loss_weight=1.0 cycle_recon_loss_type=l2 carn_fn_max_pairs=8 carn_early_pairs_max_chunk=9 reverse_noiser_arch=ms carn_projector_off=false"
export TN_AD_MISC="dmd_debug_step=off gan_grad_telemetry_every=25 interaction_grad_telemetry_every=0 texture_tripwire_every=125 sample_interval=50"   # outer steps (= every 25 generator steps; G steps on multiples of 5)
# Dec-11 (user): direction-balanced data (utils/direction_window_sampler.py): ~20% each of forward/back/left/right/
#   stationary trained windows per step, whole rides, (seed, step, rank)-indexed -> no replay on relaunch/resume.
#   Reverse threshold 0.1 (census: only 0.08% of chunks have throttle < -0.3; 0.75% < -0.1 -> 2,681 reverse windows
#   in 380 rides, none reused within 200 steps).
export TN_AD_DATA="direction_sampler_enabled=true direction_sampler_min_chunks=4 direction_sampler_active=0.3 direction_sampler_back_active=0.1 direction_sampler_still=0.1"
# 2026-12-11 (user): literature lr (generator 2e-6, fake score 2e-6/5 = 4e-7; Self Forcing / Causal Forcing / minWM),
# standard fp32 AdamW (torch, fused) instead of bitsandbytes 8-bit. fp32 master weights stay on. On resume from an
# 8-bit checkpoint the Adam moments restart (logged); lr/betas always come from the config, not the checkpoint.
export TN_AD_OPT="lr=2e-6 fake_lr=4e-7 use_8bit_adam=false"
export TN_AD_EXTRA="$TN_AD_GAN $TN_AD_CRIT $TN_AD_CARN $TN_AD_MISC $TN_AD_DATA $TN_AD_OPT"
# Stationary (step 0 -> 200, 8 nodes gbs32) and rolling (200 -> 1000, 4 nodes) names. Smokes use 1 node.
export TN_ADS_DARM=phase3_stationary_definitive_8n_asdesigned_gbs32_dec10
export TN_ADR_DARM=phase3_rolling_definitive_4n_asdesigned_branch200_gbs16_dec10
export TN_ADR_EXTRA="$TN_AD_EXTRA rolling_depth_step_seeded=true checkpoint_interval=200"
# Dec-11 1-node ROLLING smoke from the as-designed stationary s200 (job 9270247): memory/compat of the new D + decode in
# rolling, D/CARN state resume, GAN share and CARN pair gap under self-rollout. 40 steps, samples every 20.
export TN_ADRS2_DARM=phase3_rolling_definitive_1n_asdesigned_SMOKE2_dec11
export TN_ADRS2_EXTRA="$TN_ADR_EXTRA max_steps=240 checkpoint_interval=999999 sample_interval=20 gan_grad_telemetry_every=5"
export TN_ADRS2_PARENT_JOB=9270247
export TN_ADRS2_PARENT_CK=$DMD_CODE/logs/dmd10k_${TN_ADS_DARM}/dmd10k_${TN_ADS_DARM}_j9270247/phase1_step0000200.pt
# Dec-11 critic-vs-DMD-vs-GAN probe on the accepted as-designed stationary s200 (user: "the new one stops reversing after
# ~7 s; analyse the action critic rates and gradients"). Rolling path, ALL lrs 0 (model frozen at s200), every step a
# generator step; per step, depth (chunks) cycles 1/4/10/20, command alternates back/forward, DMD t cycles 900/600/300.
# Dec-11 1-node ROLLING resume smoke from the FIXED-recipe stationary smoke (job 9273492, step 30): resume with fp32
# masters (desync check across a reload), rolling-path memory, update guard, term balance. Steps 30 -> 50.
export TN_ADRS3_DARM=phase3_rolling_definitive_1n_asdesigned_FIXSMK_dec11
export TN_ADRS3_EXTRA="$TN_ADR_EXTRA max_steps=50 checkpoint_interval=999999 sample_interval=999999 gan_grad_telemetry_every=5 update_guard_every=10"
export TN_ADRS3_PARENT_JOB=9273492
export TN_ADRS3_PARENT_DARM=${TN_ADS_DARM}_1n_SMKFIX
export TN_ADRS3_PARENT_CK=$DMD_CODE/logs/dmd10k_${TN_ADS_DARM}_1n_SMKFIX/dmd10k_${TN_ADS_DARM}_1n_SMKFIX_j9273492/phase1_step0000030.pt
# Dec-11 1-node ROLLING resume smoke of the direction sampler (window-per-step mode, random depth): from the sampler
# stationary smoke j9279459 step 30, steps 30 -> 50 (4 generator steps).
export TN_ADRS4_DARM=phase3_rolling_definitive_1n_asdesigned_DSSMK_dec11
export TN_ADRS4_EXTRA="$TN_ADR_EXTRA max_steps=50 checkpoint_interval=999999 sample_interval=999999 gan_grad_telemetry_every=5 update_guard_every=10"
export TN_ADRS4_PARENT_JOB=9279459
export TN_ADRS4_PARENT_DARM=${TN_ADS_DARM}_1n_SMKDS
export TN_ADRS4_PARENT_CK=$DMD_CODE/logs/dmd10k_${TN_ADS_DARM}_1n_SMKDS/dmd10k_${TN_ADS_DARM}_1n_SMKDS_j9279459/phase1_step0000030.pt
# Dec-11 pre-flight for the 4-node 200 stationary + 800 rolling run (fp32 AdamW, lr 2e-6/4e-7), 1 node each:
#   stationary SMKFP: ODE init -> step 20 (AD_TAG=1n_SMKFP), in-training videos + full checkpoint save with fp32 state;
#   rolling ADRS5: from that step-20 checkpoint (torch-state resume), depth forced to 31 = the deepest the curriculum
#   (first_max 10, +3 per 100 from step 200) reaches by step 1000; videos + checkpoint at 30.
export TN_ADRS5_DARM=phase3_rolling_definitive_1n_asdesigned_FPSMK_dec11
export TN_ADRS5_EXTRA="$TN_ADR_EXTRA max_steps=35 checkpoint_interval=30 sample_interval=25 gan_grad_telemetry_every=5 update_guard_every=10 rolling_random_depth_min=31 rolling_random_depth_max=31 rolling_window_curriculum_first_max=31"
export TN_ADRS5_PARENT_JOB=${ADRS5_PARENT_JOB:-0}
export TN_ADRS5_PARENT_DARM=${TN_ADS_DARM}_1n_SMKFP
export TN_ADRS5_PARENT_CK=$DMD_CODE/logs/dmd10k_${TN_ADS_DARM}_1n_SMKFP/dmd10k_${TN_ADS_DARM}_1n_SMKFP_j${ADRS5_PARENT_JOB:-0}/phase1_step0000020.pt
# Dec-11 PURE ROLLING from the KL ODE init (user: "Let's just use pure rolling"): no stationary stage. Launched through
# the stationary wrapper (ODE init, fake score from the teacher, fresh CARN/D/optimizers) with the rolling recipe's
# settings on top (exact diff of the two launchers' argument sets, 2026-12-11) and the depth curriculum starting at
# step 0 (max depth 10, +3 per 100 steps). Batch 16 on 4 nodes; generator every 5th step (5 fake + 5 pixel-D updates
# per generator update, CARN F/G once).
export TN_ROLL0="dmd_42f_gt_anchor=false dmd_rolling_ctx_last_rung=false dmd_supervise_roll_mode=all ftv3_postbuild_enabled=false ladd_adjacent_chunks_enabled=false ladd_gt_transition_carn_bridge=false ladd_gt_transition_enabled=false ladd_gt_transition_gen_detach_former=false ladd_gt_transition_weight=0.0 ladd_gt_vs_fake_weight=1.0 max_rolls_per_ride=160 num_chunks_roll_forward=1 rolling_random_depth_enabled=true rolling_random_depth_max=160 rolling_random_depth_min=4 rolling_rolls_schedule_every=0 rolling_toothpaste_enabled=false rolling_window_curriculum_cap=160 rolling_window_curriculum_first_max=10 rolling_window_curriculum_increment=3 rolling_window_curriculum_stage_steps=100 rolling_window_curriculum_start_step=0 rolling_window_per_step_enabled=true rollout_frames=501 streaming_chunk_size=3 streaming_mae_collapse_threshold=0 streaming_max_length=501 streaming_min_new_frame=3 rolling_depth_step_seeded=true"
export TN_ADP_DARM=phase3_pureroll_asdesigned_dec11
# User 2026-12-11: advisor depth schedule (+3 chunks per 50 steps, hold at 34 = ~30 s). Generator EMA stays as designed
# (carncommit_long: decay 0.99 from step 30, a side copy); the raw weights are the reported model.
export TN_ADP_DEPTH="rolling_window_curriculum_stage_steps=50 rolling_window_curriculum_cap=34 rolling_random_depth_max=34"
# User 2026-12-11: CARN F and G boosted to the fake score's cadence -- 5 F/G updates per generator update (they were
# stepped once per generator update; trainer carn_fg_updates_per_gen).
export TN_ADP_FG="carn_fg_updates_per_gen=5"
export TN_ADP_EXTRA="$TN_AD_EXTRA $TN_ROLL0 $TN_ADP_DEPTH $TN_ADP_FG max_steps=1000 checkpoint_interval=100 keep_last_n_checkpoints=10 update_guard_max_resyncs=5 update_guard_move_patience=3"
export TN_ADPV2_DARM=phase3_rolling_definitive_1n_asdesigned_PROBE_critic_dec11
export TN_ADPV2_EXTRA="$TN_ADR_EXTRA update_guard=false probe_loss_motion=true probe_flip_enabled=true probe_depths=1x10 probe_dmd_ts=900x300 dfake_gen_update_ratio=1 interaction_grad_telemetry_every=1 gan_grad_telemetry_every=0 lr=0.0 gan_lr=0.0 fake_lr=0.0 forward_noiser_lr=0.0 reverse_noiser_lr=0.0 max_steps=216 checkpoint_interval=999999 sample_interval=999999"
# Verification arms (single node; investigation only):
#   ADRS  rolling smoke from the existing s200 parent (6181509), as-designed recipe, ~30 generator steps
#   ADPV  V2 teacher probe on A6 s600 with the as-designed teacher: everything frozen (generator/D/critic/fake/F/G lr 0),
#         paired throttle flip on identical inputs, depths 2/12/40, DMD t 900/600/300, back/forward.
export TN_ADRS_DARM=phase3_rolling_definitive_1n_asdesigned_SMOKE_dec10
export TN_ADRS_EXTRA="$TN_ADR_EXTRA max_steps=260 checkpoint_interval=999999 sample_interval=999999 gan_grad_telemetry_every=20 pixel_gan_g_delay=0 pixel_gan_g_ramp=10 pixel_gan_start_step=220"
export TN_ADPV_DARM=phase3_rolling_definitive_1n_asdesigned_PROBEV2_A6s600_dec10
export TN_ADPV_EXTRA="$TN_ADR_EXTRA probe_loss_motion=true probe_flip_enabled=true probe_depths=2x12x40 probe_dmd_ts=900x600x300 dfake_gen_update_ratio=1 interaction_grad_telemetry_every=1 gan_grad_telemetry_every=1 lr=0.0 critic_lr=0.0 fake_lr=0.0 forward_noiser_lr=0.0 reverse_noiser_lr=0.0 max_steps=660 checkpoint_interval=999999 sample_interval=999999"
# Dec-13 (user: "make sure that they all reuse it instead of generating new ones"): ONE shared ride manifest per data
# root, never a fresh ~31 GB scan per run. Applies to launches through tn_ad_proll_dec11.sbatch (it sources this file
# at start-up). Effective encoded_root = last encoded_root= in TN_ADP_EXTRA + AD_EXTRA_MORE (none -> carncommit_long's
# weunz base, which already defaults to the shared weunz manifest). An explicit AD_MANIFEST_PICKLE / AD_ZARR_SEARCH_PATH
# always wins. (Kept here, not in tn_ad_proll: a running job's launcher shell re-reads that file after training.)
AD_ROOT_EFF=$(echo "${TN_ADP_EXTRA:-} ${AD_EXTRA_MORE:-}" | grep -o "encoded_root=[^ ]*" | tail -1 | cut -d= -f2)
case "${AD_ROOT_EFF%/}" in
  ""|/projects/u6ye/fbots/frodobots_encoded_weunz) ;;
  /projects/u6ye/fbots/frodobots_encoded)
    export AD_MANIFEST_PICKLE=${AD_MANIFEST_PICKLE:-/scratch/u6ye/as1748.u6ye/ARRWM/analysis/.frodobots_encoded_manifest.pt}
    export AD_ZARR_SEARCH_PATH=${AD_ZARR_SEARCH_PATH:-/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout} ;;
  *) if [ -z "${AD_MANIFEST_PICKLE:-}" ]; then
       echo "[TN-ENV] encoded_root=$AD_ROOT_EFF has no shared manifest: pass AD_MANIFEST_PICKLE (refusing a mismatched one)"; exit 2
     fi ;;
esac
