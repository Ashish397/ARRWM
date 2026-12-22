#!/bin/bash
# Finalize the TF-arm eval: conjuration finalizers, combine, normalize,
# aggregate, paper report, six-axis figure.
#
# Posted through the holder command file rather than srun --overlap, because an
# overlapping step dies with the ssh session that launched it. One holder
# claims the work; the rest idle.
#
# ODE_EVAL_OUT is load-bearing: the finalize sbatch defaults to the SHIPPED-arm
# run directory (eval_step500_panel32), which must not be written to.
set -uo pipefail
HERE=${TF_SCRIPTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
unset TF_FBOTS TF_ZARR_ROOT TF_ZARR_SRC TF_MOTION_ROOT TF_CAPTION_ROOT \
      TF_POOL TF_MANIFEST TF_SS_VAE TF_LMDB_OUT TF_TRAIN_OUT TF_CODE TF_ROOT \
      TF_PY TF_CTRL TF_RUN TF_LOG TF_BATCH TF_NSHARDS TF_TRAIN_NODES TF_HF_HOME TF_TORCH_HOME
source "$HERE/tf_env.sh" || { echo "FATAL: cannot source tf_env.sh"; exit 1; }
tf_offline_env
mkdir -p "$TF_CTRL/claims"
if ! mkdir "$TF_CTRL/claims/finalize" 2>/dev/null; then
  echo "finalize already claimed; idling"; exit 0
fi
export ODE_EVAL_OUT="$TF_ROOT/tf_ablation/eval_step500/scoring"
echo "[finalize] claimed by $(hostname); ODE_EVAL_OUT=$ODE_EVAL_OUT"
bash "$TF_CODE/sbatch/u6ye/ode_step500_eval_finalize.sbatch"
rc=$?
echo "[finalize] exited rc=$rc"
[ $rc -eq 0 ] && touch "$TF_CTRL/claims/finalize.done" \
              || rmdir "$TF_CTRL/claims/finalize" 2>/dev/null
exit $rc
