#!/bin/bash
# Read-only check that everything the TF recording needs is present.
# Run this FIRST when the cluster comes back. It submits nothing and writes
# nothing outside the control dir. Exit 0 = ready to record.
#
# The training corpus (zarr rides, motion, ss_vae, window pool, ride manifest)
# lived on u6ex; the u6ye tree only ever held evaluation assets. Expect this to
# report missing inputs on the first run -- that list IS the staging worklist.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/tf_env.sh"

miss=0
ok()   { printf '  ok      %s\n' "$1"; }
bad()  { printf '  MISSING %s\n' "$1"; miss=$((miss+1)); }
chk()  { [ -e "$1" ] && ok "$1" || bad "$1"; }

echo "== TF ablation preflight (project ${TF_PROJECT}, account ${TF_ACCOUNT}) =="
echo "-- code and environment"
chk "$TF_CODE"
chk "$TF_PY"
chk "$TF_CODE/gen_lmdb_14e_tf.py"
chk "$TF_CODE/utils/causal_chain_tf.py"
chk "$TF_CODE/configs/default_config.yaml"
chk "$TF_TEACHER_CFG"

echo "-- teacher and recording inputs"
chk "$TF_TEACHER_CKPT"
chk "$TF_MANIFEST"
chk "$TF_POOL"
chk "$TF_MOTION_ROOT"

echo "-- ss_vae checkpoint (path comes from the teacher config)"
if [ -e "$TF_TEACHER_CFG" ]; then
  SSV=$("$TF_PY" - "$TF_TEACHER_CFG" <<'PY' 2>/dev/null
import sys
from omegaconf import OmegaConf
print(str(OmegaConf.load(sys.argv[1]).get("ss_vae_checkpoint", "")))
PY
)
  [ -n "${SSV:-}" ] && chk "$SSV" || bad "ss_vae_checkpoint (unreadable from config)"
else
  bad "ss_vae_checkpoint (teacher config absent)"
fi

echo "-- zarr rides referenced by the window pool"
if [ -e "$TF_POOL" ]; then
  "$TF_PY" - "$TF_POOL" <<'PY'
import json, os, sys
pool = json.load(open(sys.argv[1]))
pool = pool["windows"] if isinstance(pool, dict) else pool
zs = sorted({w["zarr_path"] for w in pool})
missing = [z for z in zs if not os.path.exists(z)]
print(f"  {len(pool)} windows over {len(zs)} rides; {len(missing)} rides missing")
for z in missing[:10]:
    print(f"  MISSING {z}")
if len(missing) > 10:
    print(f"  ... and {len(missing)-10} more")
sys.exit(1 if missing else 0)
PY
  [ $? -ne 0 ] && miss=$((miss+1))
else
  bad "window pool (cannot check rides)"
fi

echo "-- writable outputs"
for d in "$TF_CTRL" "$TF_RUN" "$TF_LOG" "$TF_LMDB_OUT" "$TF_TRAIN_OUT"; do
  mkdir -p "$d" 2>/dev/null && [ -w "$d" ] && ok "$d (writable)" || bad "$d (not writable)"
done

echo
if [ "$miss" -eq 0 ]; then
  echo "PREFLIGHT OK -- ready to record."
else
  echo "PREFLIGHT INCOMPLETE -- $miss item(s) to stage before recording."
fi
exit $miss
