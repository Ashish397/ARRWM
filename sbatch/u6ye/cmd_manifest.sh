#!/bin/bash
# Build the ride manifest ONCE across the whole fleet. Every holder runs this;
# an atomic mkdir claim means exactly one does the work and the other 31 exit
# immediately. Detached from any ssh session, so it survives disconnection.
set -uo pipefail
HERE=${TF_SCRIPTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
# The holder exported these at startup, possibly from an older tf_env.sh.
# `: "${VAR:=default}"` does NOT override an already-set variable, so a
# stale exported path would silently win over the corrected file.
unset TF_FBOTS TF_ZARR_ROOT TF_ZARR_SRC TF_MOTION_ROOT TF_CAPTION_ROOT \
      TF_POOL TF_MANIFEST TF_SS_VAE TF_LMDB_OUT TF_TRAIN_OUT TF_CODE TF_ROOT \
      TF_PY TF_CTRL TF_RUN TF_LOG TF_BATCH TF_NSHARDS TF_TRAIN_NODES TF_HF_HOME TF_TORCH_HOME
source "$HERE/tf_env.sh" || { echo "FATAL: cannot source tf_env.sh"; exit 1; }
mkdir -p "$TF_CTRL/claims"
if ! mkdir "$TF_CTRL/claims/manifest" 2>/dev/null; then
  echo "manifest already claimed by another holder; idling"
  exit 0
fi
echo "[manifest] claimed by $(hostname) job ${TF_HOLDER_JOBID:-?}"
bash "$HERE/build_manifest.sh"
rc=$?
[ $rc -eq 0 ] && touch "$TF_CTRL/claims/manifest.done" \
              || rmdir "$TF_CTRL/claims/manifest" 2>/dev/null
exit $rc
