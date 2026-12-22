#!/bin/bash
# Additions to dec_env.sh for ARM C (the DMD model trained from the MSE ODE
# checkpoint), evaluated through the ENGINE path of the published "Ours" row.
# dec_env.sh itself is sourced unchanged (other queued jobs read it).

source "${DEC_ENV:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env.sh}"

: "${ARM_C_ID:=ours_mseinit}"            # evaluation model ID
: "${ARM_C_TAG:=mseinit}"                # filename tag (ours_panel32.py forbids '_')
: "${ARM_C_LABEL:=ARRWM DMD mseinit}"
: "${ARM_C_DIR:=$DEC_ROOT/$ARM_C_ID}"
: "${ARM_C_FLEET:=$ARM_C_DIR/fleet30s/$ARM_C_ID}"
: "${ARM_C_LEAN:=$ARM_C_DIR/ckpt/phase1_step0001000.pt.lean.pt}"
: "${DMD_DONE_MARKER:=$DEC_ROOT/dmd_mse/state/DONE_STEP1000}"

# Engine tree of the published "Ours" rows (read-only; hashes pinned below).
: "${ENGINE_ROOT:=/scratch/u6ye/as1748.u6ye/ARRWM}"
: "${ENGINE_SCRIPT:=$ENGINE_ROOT/interactive/external_models/ours_panel32.py}"
: "${ENGINE_PANEL:=$ENGINE_ROOT/grids/eval/panel32_locked_v3.json}"
: "${ENGINE_HF_HOME:=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache}"

# Published "Ours" (no-GAN) row: lean checkpoint and reference fleet.
: "${REF_LEAN:=/projects/u6ye/as1748.u6ye/u6qf_copy/ckpts/no_gan/phase1_step0001000.pt.lean.pt}"
: "${REF_LEAN_SHA256:=0f9eb31579ce0a2a33a56e7b1aa26ed95caa832d8b12416a3c416497c2da2bc5}"
: "${REF_LEAN_BYTES:=2942940839}"
: "${REF_NOGAN_FLEET:=$REF_FLEET/ours_nogan}"
: "${SELFCHECK_CONTEXT:=frodobots-u31}"   # shard 0 of 32 in the locked order

# sha256 of the engine-path files that produced the published rows
# (identical in ~/ARRWM, u6qf_copy/ARRWM and the scratch tree on 2026-12-03).
ENGINE_PINS=(
  "0ebaa552c17e9674e5907b4899bdda36d78a7ef6a4d79851a17cda839ba754c8  interactive/engine.py"
  "783d3ce26ce51890448213e0090ab1234b80b41eeb86fdcf0dbaa6a0e23699ae  interactive/external_models/ours_panel32.py"
  "e922c1ad3353e142cb36b17d8a979f0c3199f219c555fe81722ece52612250f4  interactive/engine_api.py"
  "0f64d6b68e7ebd57fe478b1912aaa290c93777220ffa85598a2ff46bd57fea27  utils/play_world_model.py"
  "49030e1f24bf0363a05cad400c3b57b35d5061ee204f579eaa3a7ab33eb1b313  utils/wan_wrapper.py"
  "978f4d74b0db012b28e7ba74a8a452d0e6da586909a769b995b8c9f10516145b  utils/infinity_rope.py"
  "5b6dc30d784db3240cd45d0775f1de9c2f004de275c798bb1140a3ef4bf4df46  model/carn_commit.py"
  "0b07881eb806ba06696b0690a9df96e92ef24017a00091f7e39368d38ce902b4  model/forward_noiser.py"
  "6e37e2ff5108c18b30586abcaba0ceecc45ffc468e1972a553989416e945f2e3  wan/modules/causal_model.py"
  "f3347afbb771cd6ec9593c156e3ed86cf4efc5a56b69fb20316e859894bbe6f8  configs/action_forcing_phase3_dmd.yaml"
  "70dae0ba44d76d562927dda45767e5360837a53a8e4f374977a2df30aa59f98d  grids/eval/panel32_manifest.py"
)
# Conjuration audit / review as used for the PUBLISHED DMD rows (32 salient
# mobile classes, no full-window triage); the pinned runtime tree holds the later
# 80-class version used for the step-500 ODE rows.
ERA_PINS=(
  "4e5dd54f6af8fc9c35886cfe7c76b37e66e0331eeed5a7bc9cc2d462fa4c3802  grids/eval/panel32_conjuration_v2_audit.py"
  "a25d8dbe11ad0fb9ee1a7583f077f2c381a2212e4f1f9420af9bf7a1a271265c  grids/eval/panel32_conjuration_v2_review.py"
)

# usage: dec_verify_pins ROOT "sha  relpath"...
dec_verify_pins() {
  local root=$1 line want rel got; shift
  for line in "$@"; do
    want=${line%% *}; rel=${line##* }
    [ -s "$root/$rel" ] || dec_die "pinned file missing: $root/$rel"
    got=$(sha256sum "$root/$rel" | cut -d' ' -f1)
    [ "$got" = "$want" ] || dec_die "pinned file changed: $root/$rel ($got, expected $want)"
  done
}

# Environment of sbatch/u6qf/ours_panel32_holder_action.sh (the published
# "Ours" generation), with the u6qf scratch root replaced by its u6ye
# equivalents.  Nothing may be written into the scratch tree.
dec_engine_env() {
  export PATH="$(dirname "$PY"):$PATH"
  export PYTHONPATH="$ENGINE_ROOT"
  export HF_HOME="$ENGINE_HF_HOME" TORCH_HOME="$DEC_TORCH_HOME"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export OMP_NUM_THREADS=${DEC_OMP:-8}
  export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export TORCHINDUCTOR_CACHE_DIR="${1:-/tmp/arrwm_dec_inductor_$$}"
  unset ARRWM_CODE_ROOT ARRWM_MOTION_ROOT
}

# Path of the step-1000 checkpoint: ARM_C_FULL_CKPT, else the watcher's marker.
dec_resolve_arm_c_ckpt() {
  local ckpt=${ARM_C_FULL_CKPT:-}
  if [ -z "$ckpt" ]; then
    [ -s "$DMD_DONE_MARKER" ] || dec_die "no ARM_C_FULL_CKPT and marker missing: $DMD_DONE_MARKER"
    ckpt=$(grep -m1 '^checkpoint=' "$DMD_DONE_MARKER" | cut -d= -f2-)
  fi
  case "$ckpt" in */phase1_step0001000.pt) ;; *) dec_die "not a step-1000 checkpoint path: '$ckpt'" ;; esac
  [ -s "$ckpt" ] || dec_die "checkpoint missing: $ckpt"
  [ "$(stat -c %s "$ckpt")" -gt 10000000000 ] || dec_die "checkpoint is implausibly small: $ckpt"
  echo "$ckpt"
}
