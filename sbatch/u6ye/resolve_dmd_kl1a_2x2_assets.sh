#!/bin/bash
# Resolve transferred assets from a small set of known u6ye locations. This
# never searches or references another allocation/account.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/dmd_kl1a_2x2_env.sh"

pick() {
  local kind=$1 name=$2
  shift 2
  local candidate
  for candidate in "$@"; do
    if { [ "$kind" = file ] && [ -s "$candidate" ]; } || \
       { [ "$kind" = dir ] && [ -d "$candidate" ]; }; then
      printf -v "$name" '%s' "$candidate"
      export "$name"
      printf 'resolved %-20s %s\n' "$name" "$candidate"
      return 0
    fi
  done
  printf 'unresolved %-18s candidates:' "$name" >&2
  printf ' %s' "$@" >&2
  printf '\n' >&2
  return 1
}

ok=0
pick dir DMD_ENCODED_ROOT \
  "$DMD_ENCODED_ROOT" \
  "$DMD_ROOT/tf_ablation/assets/frodobots_encoded_weunz" \
  /projects/u6ye/u6ex/fbots/frodobots_encoded_weunz \
  /projects/u6ye/fbots/frodobots_encoded_weunz || ok=1
pick dir DMD_HOLDOUT_ROOT \
  "$DMD_HOLDOUT_ROOT" \
  "$DMD_ROOT/tf_ablation/assets/frodobots_encoded_weu_holdout" \
  /projects/u6ye/u6ex/fbots/frodobots_encoded_weu_holdout \
  /projects/u6ye/fbots/frodobots_encoded_weu_holdout || ok=1
pick file DMD_MANIFEST \
  "$DMD_MANIFEST" \
  "$DMD_CODE/analysis/.dmd_weunz_manifest_min69.pt" \
  "$DMD_ROOT/tf_ablation/assets/.dmd_weunz_manifest_min69.pt" || ok=1
pick file DMD_TEACHER_CKPT \
  "$DMD_TEACHER_CKPT" \
  "$DMD_ROOT/runtime/causal_lora_step0005000.pt" \
  "$DMD_ROOT/v14e_pca8_raw/causal_lora_step0005000.pt" || ok=1
pick dir DMD_HF_CACHE \
  "$DMD_HF_CACHE" \
  "$DMD_ROOT/tf_ablation/assets/hf_cache" \
  "$DMD_ROOT/runtime/hf_cache" || ok=1
pick file DMD_BUNDLE \
  "$DMD_BUNDLE" \
  "$DMD_ROOT/runtime/decoder_shaped_all_residual_seed0.pt" \
  "$DMD_ROOT/runtime/ARRWM_data/gan_aligned_discrimination/surrogate_field_2708/local_vjp_granular_audit_r0_h6158256/exact_residual_ladder_2808/decoder_shaped_all_residual_seed0.pt" \
  /projects/u6ye/u6qf/ARRWM_straggler/ARRWM_data/gan_aligned_discrimination/surrogate_field_2708/local_vjp_granular_audit_r0_h6158256/exact_residual_ladder_2808/decoder_shaped_all_residual_seed0.pt || ok=1

[ "$ok" -eq 0 ] || exit 1
mkdir -p "$DMD_CAMPAIGN"
temp="$DMD_CAMPAIGN/.resolved_assets.env.tmp.$$"
{
  printf 'DMD_ENCODED_ROOT=%q\n' "$DMD_ENCODED_ROOT"
  printf 'DMD_HOLDOUT_ROOT=%q\n' "$DMD_HOLDOUT_ROOT"
  printf 'DMD_MANIFEST=%q\n' "$DMD_MANIFEST"
  printf 'DMD_TEACHER_CKPT=%q\n' "$DMD_TEACHER_CKPT"
  printf 'DMD_HF_CACHE=%q\n' "$DMD_HF_CACHE"
  printf 'DMD_BUNDLE=%q\n' "$DMD_BUNDLE"
} >"$temp"
mv "$temp" "$DMD_CAMPAIGN/resolved_assets.env"
echo "DMD_ASSETS_RESOLVED $DMD_CAMPAIGN/resolved_assets.env"

