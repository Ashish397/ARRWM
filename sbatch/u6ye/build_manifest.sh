#!/bin/bash
# Build the ride manifest ONCE on u6ye, against the u6ye corpus.
#
# Not posted through the holder command file on purpose: that would have all 32
# holders scanning 2,639 rides and writing the same ~21 GB path concurrently.
# Run it inside ONE holder instead:
#   srun --overlap --jobid=<holder> --ntasks=1 bash sbatch/u6ye/build_manifest.sh
#
# The manifest is a cache keyed on (encoded_root, n_zarr_files), so a u6ex-built
# copy would be rejected here anyway -- it has to be built against
# /projects/u6ye/fbots/frodobots_encoded_weunz.
set -uo pipefail
HERE=${TF_SCRIPTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
# The holder exported these at startup, possibly from an older tf_env.sh.
# `: "${VAR:=default}"` does NOT override an already-set variable, so a
# stale exported path would silently win over the corrected file.
unset TF_FBOTS TF_ZARR_ROOT TF_ZARR_SRC TF_MOTION_ROOT TF_CAPTION_ROOT \
      TF_POOL TF_MANIFEST TF_SS_VAE TF_LMDB_OUT TF_TRAIN_OUT TF_CODE TF_ROOT \
      TF_PY TF_CTRL TF_RUN TF_LOG TF_BATCH TF_NSHARDS TF_TRAIN_NODES TF_HF_HOME TF_TORCH_HOME
source "$HERE/tf_env.sh" || { echo "FATAL: cannot source tf_env.sh"; exit 1; }
tf_offline_env
cd "$TF_CODE"
mkdir -p "$(dirname "$TF_MANIFEST")"

echo "[manifest] encoded_root=$TF_ZARR_ROOT"
echo "[manifest] caption_root=$TF_CAPTION_ROOT"
echo "[manifest] motion_root=$TF_MOTION_ROOT"
echo "[manifest] out=$TF_MANIFEST"
echo "[manifest] start $(date -Is) on $(hostname)"

PYTHONPATH="$TF_CODE:$TF_CODE/action-forcing" \
ENC="$TF_ZARR_ROOT" CAP="$TF_CAPTION_ROOT" MOT="$TF_MOTION_ROOT" OUT="$TF_MANIFEST" \
"$TF_PY" - <<'PY'
import logging, os, torch
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
from utils.zarr_dataset import build_ride_manifest
out = os.environ["OUT"]
rides = build_ride_manifest(
    encoded_root=os.environ["ENC"],
    caption_root=os.environ["CAP"],
    motion_root=os.environ["MOT"],
    cache_path=out,
)
print(f"[manifest] rides indexed: {len(rides)}")
d = torch.load(out, map_location="cpu")
print(f"[manifest] cache keys: root={d.get('encoded_root')} n_zarr={d.get('n_zarr_files')} "
      f"rides={len(d.get('rides', []))}")
PY
rc=$?
echo "[manifest] done rc=$rc $(date -Is)"
exit $rc
