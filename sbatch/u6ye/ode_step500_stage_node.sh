#!/bin/bash
# Copy immutable hot assets once per allocated u6ye node. Four GPU workers on
# the node then share the node-local copy instead of multiplying project-FS IO.
set -euo pipefail
: "${ARM:?ARM must be set}"
: "${ODE_NODE_STAGE:?ODE_NODE_STAGE must be an explicit /tmp path}"

case "$ODE_NODE_STAGE" in /tmp/arrwm_ode500_*) ;; *) echo "unsafe node stage: $ODE_NODE_STAGE" >&2; exit 2 ;; esac

ROOT=/projects/u6ye/u6qf/ode14e_straggler
RUNTIME=$ROOT/runtime
mkdir -p "$ODE_NODE_STAGE/Wan2.1-T2V-1.3B"

cp --reflink=auto "$RUNTIME/causal_lora_step0005000.pt" "$ODE_NODE_STAGE/"
cp --reflink=auto "$RUNTIME/Wan2.1-T2V-1.3B/config.json" "$ODE_NODE_STAGE/Wan2.1-T2V-1.3B/"
cp --reflink=auto "$RUNTIME/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors" "$ODE_NODE_STAGE/Wan2.1-T2V-1.3B/"
cp --reflink=auto "$RUNTIME/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth" "$ODE_NODE_STAGE/Wan2.1-T2V-1.3B/"

case "$ARM" in
  local_kl)
    cp --reflink=auto "$ROOT/run_rollkl10k1a_strict1/action_ode_step0000500.pt" "$ODE_NODE_STAGE/student.pt"
    ;;
  pointwise_mse)
    cp --reflink=auto "$ROOT/run_roll10k1a_strict1/action_ode_step0000500.pt" "$ODE_NODE_STAGE/student.pt"
    ;;
  *) echo "bad arm $ARM" >&2; exit 2 ;;
esac

# Sizes catch interrupted copies cheaply. Final authoritative SHA values are
# verified once before submission and are also recorded by every output sidecar.
test "$(stat -c %s "$ODE_NODE_STAGE/causal_lora_step0005000.pt")" -eq 4984681589
test "$(stat -c %s "$ODE_NODE_STAGE/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors")" -eq 5676070424
test "$(stat -c %s "$ODE_NODE_STAGE/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")" -eq 507609880
case "$ARM" in
  local_kl) test "$(stat -c %s "$ODE_NODE_STAGE/student.pt")" -eq 5966257917 ;;
  pointwise_mse) test "$(stat -c %s "$ODE_NODE_STAGE/student.pt")" -eq 5966258922 ;;
esac
touch "$ODE_NODE_STAGE/READY"
