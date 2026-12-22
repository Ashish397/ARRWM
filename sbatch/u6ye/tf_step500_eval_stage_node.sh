#!/bin/bash
# Stage the immutable Panel32 inference assets once on each holder node.
set -euo pipefail

: "${TF_EVAL_NODE_STAGE:?TF_EVAL_NODE_STAGE must be set}"
case "$TF_EVAL_NODE_STAGE" in
  /tmp/arrwm_tf500eval_*) ;;
  *) echo "unsafe node stage: $TF_EVAL_NODE_STAGE" >&2; exit 2 ;;
esac

ROOT=/projects/u6ye/u6qf/ode14e_straggler
RUNTIME=$ROOT/runtime
mkdir -p "$TF_EVAL_NODE_STAGE/Wan2.1-T2V-1.3B"

cp --reflink=auto "$RUNTIME/causal_lora_step0005000.pt" \
  "$TF_EVAL_NODE_STAGE/causal_lora_step0005000.pt"
cp --reflink=auto "$RUNTIME/Wan2.1-T2V-1.3B/config.json" \
  "$TF_EVAL_NODE_STAGE/Wan2.1-T2V-1.3B/config.json"
cp --reflink=auto "$RUNTIME/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors" \
  "$TF_EVAL_NODE_STAGE/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors"
cp --reflink=auto "$RUNTIME/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth" \
  "$TF_EVAL_NODE_STAGE/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
cp --reflink=auto \
  "$ROOT/tf_ablation/train/run_tf10k/action_ode_step0000500.pt" \
  "$TF_EVAL_NODE_STAGE/tf10k.pt"
cp --reflink=auto \
  "$ROOT/tf_ablation/train/run_tfkl10k/action_ode_step0000500.pt" \
  "$TF_EVAL_NODE_STAGE/tfkl10k.pt"

test "$(stat -c %s "$TF_EVAL_NODE_STAGE/causal_lora_step0005000.pt")" -eq 4984681589
test "$(stat -c %s "$TF_EVAL_NODE_STAGE/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors")" -eq 5676070424
test "$(stat -c %s "$TF_EVAL_NODE_STAGE/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")" -eq 507609880
test "$(stat -c %s "$TF_EVAL_NODE_STAGE/tf10k.pt")" -eq 5966258858
test "$(stat -c %s "$TF_EVAL_NODE_STAGE/tfkl10k.pt")" -eq 5966257853
touch "$TF_EVAL_NODE_STAGE/READY"

