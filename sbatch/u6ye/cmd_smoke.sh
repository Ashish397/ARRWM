#!/bin/bash
# POST THIS FIRST. One GPU, two windows, all nine variants: proves the whole
# TF recording path end to end before any fleet-scale work is posted.
#
# Checks, in order: the teacher loads, the GT-context chain runs, the files
# land in the chained layout with the `context: "gt"` tag, and the dataset can
# read them back in GT mode with the right shapes.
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# PER HOLDER. Every holder runs whatever is posted, so a shared directory means
# 32 nodes rm -rf'ing each other's output inside the same 20 s window and
# failing in ways that look like code bugs.
# One holder runs the smoke; the rest idle. No point in 31 GPUs redoing the
# same three windows, and it keeps the logs readable.
mkdir -p "$TF_CTRL/claims"
if ! mkdir "$TF_CTRL/claims/smoke" 2>/dev/null; then
  echo "smoke already claimed; idling"; exit 0
fi
SMOKE_OUT="${TF_ROOT}/tf_ablation/lmdb/_smoke_${TF_HOLDER_JOBID:-$(hostname)}"

# SPEED: do not serialise on the full 2,639-ride manifest just to learn whether
# the recorder works. Build a mini manifest covering only the windows the smoke
# touches (seconds, not tens of minutes) and validate against that. The full
# manifest build continues in parallel on another holder and is what the real
# recording uses.
SMOKE_MANIFEST="${TF_ROOT}/tf_ablation/assets/.ride_manifest_smoke.pt"
if [ ! -s "$TF_MANIFEST" ] && [ ! -s "$SMOKE_MANIFEST" ]; then
  echo "== 0/3 building mini manifest for the smoke windows =="
  mkdir -p "$(dirname "$SMOKE_MANIFEST")"
  PYTHONPATH="$TF_CODE:$TF_CODE/action-forcing" \
  POOL="$TF_POOL" ENC="$TF_ZARR_ROOT" CAP="$TF_CAPTION_ROOT" MOT="$TF_MOTION_ROOT" \
  OUT="$SMOKE_MANIFEST" NW=3 \
  "$TF_PY" - <<'PY' || exit 1
import json, os, torch
from pathlib import Path
from utils.zarr_dataset import _index_single_zarr, _MANIFEST_VERSION
pool = json.load(open(os.environ["POOL"]))
pool = pool["windows"] if isinstance(pool, dict) else pool
want, seen = [], set()
for w in pool:
    z = w["zarr_path"]
    if z in seen:
        continue
    seen.add(z); want.append(z)
    if len(want) >= int(os.environ["NW"]):
        break
enc = Path(os.environ["ENC"]); cap = Path(os.environ["CAP"]); mot = Path(os.environ["MOT"])
rides = []
for z in want:
    zp = enc / Path(z).name                      # same ride, u6ye corpus
    pe, attrs, n_lat = _index_single_zarr(zp, cap, mot)
    rides.append({"zarr_path": str(zp), "prompt_embeds": pe,
                  "attrs": attrs, "n_latent_frames": int(n_lat)})
    print(f"  indexed {zp.name}: n_latent_frames={n_lat}")
torch.save({"version": _MANIFEST_VERSION, "encoded_root": str(enc),
            "n_zarr_files": len(sorted(enc.glob('*.zarr'))), "rides": rides},
           os.environ["OUT"])
print(f"  mini manifest: {len(rides)} rides -> {os.environ['OUT']}")
PY
fi
# Prefer the real manifest the moment it exists.
[ -s "$TF_MANIFEST" ] || TF_MANIFEST="$SMOKE_MANIFEST"
echo "[smoke] using manifest: $TF_MANIFEST"
rm -rf "$SMOKE_OUT"; mkdir -p "$SMOKE_OUT"
cd "$TF_CODE"

echo "== 1/3 record a few windows (packed clean_x, GT actions) =="
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH="$TF_CODE:$TF_CODE/action-forcing" \
GL_ARR="$TF_CODE" GL_CONFIG="$TF_TEACHER_CFG" GL_CKPT="$TF_TEACHER_CKPT" \
GL_POOL="$TF_POOL" GL_MANIFEST="$TF_MANIFEST" GL_OUT="$SMOKE_OUT" \
GL_MOTION_ROOT="$TF_MOTION_ROOT" GL_ENCODED_ROOT="$TF_ZARR_ROOT" GL_CAPTION_ROOT="$TF_CAPTION_ROOT" GL_TRAIN_WINDOWS="$TF_POOL" GL_WAN_ROOT="${TF_ROOT}/runtime" GL_FRAMES="${TF_FRAMES:-27}" GL_STEPS=20 \
GL_NUM=3 GL_SHARD=0 GL_NSHARDS=1 \
"$TF_PY" gen_lmdb_14e_tf.py || exit 1

echo "== 2/3 read back through the legacy reader =="
PYTHONPATH="$TF_CODE:$TF_CODE/action-forcing" AF_NUM_FRAMES="${TF_FRAMES:-27}" \
AF_SNAPSHOT_STEPS="0,15,18,19,-1" AF_EVAL_STEPS=20 \
"$TF_PY" - "$SMOKE_OUT" <<'PY' || exit 1
import glob, sys, torch
root = sys.argv[1]
files = sorted(glob.glob(f"{root}/*.pt"))
assert files, "no .pt files were written"
d = torch.load(files[0], map_location="cpu", weights_only=False)
F = d["num_frames"]
assert d["context"] == "gt" and d["actions"] == "gt", (d.get("context"), d.get("actions"))
assert tuple(d["trajectory"].shape[:2]) == (5, F), d["trajectory"].shape
assert d["z_noisy"].shape[0] == F and d["z_clean"].shape[0] == F
print(f"  {len(files)} files | trajectory {tuple(d['trajectory'].shape)} | "
      f"frames={F} ctx={d['context_frames']} | snapshots={d['snapshot_steps']}")
print(f"  teacher x0 stats: {d['teacher_stats']}")
print("  SMOKE OK")
PY

echo "== 3/3 decode GT vs teacher-forced for review =="
PYTHONPATH="$TF_CODE:$TF_CODE/action-forcing" \
SM="$SMOKE_OUT" WAN="${TF_ROOT}/runtime/Wan2.1-T2V-1.3B" \
"$TF_PY" "$TF_CODE/sbatch/u6ye/tf_decode_samples.py" || echo "(decode step failed; recording itself is still valid)"
echo "SMOKE COMPLETE"
