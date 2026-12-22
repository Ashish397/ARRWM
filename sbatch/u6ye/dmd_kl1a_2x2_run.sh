#!/bin/bash
# Map one named arm onto the audited definitive Phase-3 recipe.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/dmd_kl1a_2x2_env.sh"

: "${DMD_PHASE:?DMD_PHASE must be stationary or rolling}"
: "${DMD_ARM:?DMD_ARM must name one 2x2 treatment}"
PHASE3_AXIS=base_v2
GAN_OFF='gan_enabled=false gan_loss_weight=0.0 surrogate_decoder_shaped_enabled=false surrogate_decoder_fresh_disc_order=false pix_gan_weight=0.0 ladd_gt_vs_fake_enabled=false ladd_gt_transition_enabled=false ladd_adjacent_chunks_enabled=false gan_pixel_texture_enabled=false gan_of_enabled=false'
GAN_ON='gan_enabled=true gan_loss_weight=1.0 surrogate_decoder_shaped_enabled=true surrogate_decoder_fresh_disc_order=true pix_gan_weight=0.0175 ladd_gt_vs_fake_enabled=true ladd_gt_transition_enabled=false ladd_adjacent_chunks_enabled=false gan_pixel_texture_enabled=false gan_of_enabled=false'
case "$DMD_ARM" in
  commit_tn)
    AXIS_EXTRA="reverse_noiser_internalize_weight=0.0 $GAN_OFF"
    ;;
  commit_tn_internalize)
    AXIS_EXTRA="reverse_noiser_internalize_weight=0.25 $GAN_OFF"
    ;;
  commit_tn_gan)
    AXIS_EXTRA="reverse_noiser_internalize_weight=0.0 $GAN_ON"
    ;;
  commit_tn_internalize_gan)
    AXIS_EXTRA="reverse_noiser_internalize_weight=0.25 $GAN_ON"
    ;;
  *) echo "invalid DMD_ARM=$DMD_ARM" >&2; exit 2 ;;
esac

# Explicitly pin the paper settings after every historical override. All four
# arms use Temporal Normalisation and CARN cache commit; only internalisation
# and GAN differ.
PAPER_COMMON='stat_anchor_loss_weight=1.0 stat_anchor_mode=gt_window stat_anchor_use_clean_match_offset=false stat_anchor_match_k=2 stat_anchor_M2_short_weight=0.1 stat_anchor_M2_long_weight=0.0 stat_anchor_TV_short_weight=0.1 stat_anchor_TV_long_weight=0.0 stat_anchor_M1_short_weight=6e-8 stat_anchor_M1_long_weight=0.0 stat_anchor_MEAN_short_weight=0.9 stat_anchor_MEAN_long_weight=0.0 stat_anchor_SOS_short_weight=0.0 stat_anchor_SOS_long_weight=0.0 stat_anchor_STD_short_weight=0.0 stat_anchor_STD_long_weight=0.0 stat_anchor_rel_tol_short=0.0 stat_anchor_rel_tol_long=0.0 forward_noiser_enabled=true forward_noiser_cycle_enabled=true reverse_noiser_dedrift_enabled=true reverse_noiser_dedrift_apply_to_commit=true reverse_noiser_commit_use_absolute_level=true reverse_noiser_preserve_moments=true reverse_noiser_commit_alpha=0.125 reverse_noiser_commit_start_step=150 reverse_noiser_commit_ramp_steps=100 reverse_noiser_commit_max_relative_shift=0.015'

export PHASE3_AXIS PHASE3_EXTRA_OVERRIDES="$PAPER_COMMON $AXIS_EXTRA"
export PHASE3_CODE_ROOT="$DMD_CODE" PHASE3_LOG_ROOT="$DMD_LOG_ROOT"
export PHASE3_PYTHON="$DMD_PY" PHASE3_BUNDLE="$DMD_BUNDLE"
export ARRWM_CODE_ROOT="$DMD_CODE" ARRWM_LOG_ROOT="$DMD_LOG_ROOT"
export ARRWM_CONDA_ACTIVATE="$DMD_CONDA_ACTIVATE" ARRWM_CONDA_ENV="$DMD_CONDA_ENV"
export ARRWM_HF_CACHE="$DMD_HF_CACHE" ARRWM_DMD_MANIFEST="$DMD_MANIFEST"
export ARRWM_ENCODED_ROOT="$DMD_ENCODED_ROOT" ARRWM_HOLDOUT_ROOT="$DMD_HOLDOUT_ROOT"
export ARRWM_TEACHER_CKPT="$DMD_TEACHER_CKPT" ODE_CKPT="$DMD_ODE_CKPT"
export COMMITDEDRIFT=true

if [ "${DMD_LAUNCH_DRY_RUN:-0}" = 1 ]; then
  printf 'phase=%s arm=%s axis=%s ode=%s\n' \
    "$DMD_PHASE" "$DMD_ARM" "$PHASE3_AXIS" "$ODE_CKPT"
  printf 'overrides=%s\n' "$PHASE3_EXTRA_OVERRIDES"
  exit 0
fi

case "$DMD_PHASE" in
  stationary)
    export PHASE3_EXPECTED_NODES=8
    export PHASE3_DARM_OVERRIDE="kl1a_s200_${DMD_ARM}_u6ye"
    exec bash "$DMD_CODE/sbatch/u6qf/run_phase3_stationary_definitive_8node.sbatch"
    ;;
  rolling)
    : "${DMD_STATIONARY_JOB:?rolling requires DMD_STATIONARY_JOB}"
    export PHASE3_EXPECTED_NODES=4
    export PHASE3_PARENT_JOB="$DMD_STATIONARY_JOB"
    export PHASE3_PARENT_DARM_OVERRIDE="kl1a_s200_${DMD_ARM}_u6ye"
    export PHASE3_DARM_OVERRIDE="kl1a_roll_${DMD_ARM}_u6ye"
    export PHASE3_MAX_STEPS_OVERRIDE="${DMD_ROLLING_STEPS:-5000}"
    exec bash "$DMD_CODE/sbatch/u6qf/run_phase3_rolling_definitive_4node.sbatch"
    ;;
  *) echo "invalid DMD_PHASE=$DMD_PHASE" >&2; exit 2 ;;
esac
