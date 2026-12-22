#!/bin/bash
# POST THIS AFTER RECORDING COMPLETES. Trains the two teacher-forced arms.
#
# WHY THIS IS NOT ONE NODE PER ARM. The arms being compared against,
# roll10k1a_strict1 and rollkl10k1a_strict1, trained on 8 nodes x 4 GPUs = 32
# ranks. batch_size is 1 per rank and grad accumulation is refused by the
# config, so world size IS the effective batch: one node would mean an 8x
# smaller batch at an unchanged lr=2e-6 over the same 500 steps. That is a
# different experiment, not a slower one. So each arm is trained by EIGHT
# cooperating holders joined into one torchrun job.
#
# Holders are separate Slurm allocations, so they cannot be joined with srun.
# They rendezvous over c10d instead: rank 0 publishes its hostname into the
# control dir and the other seven join it. This keeps the no-requeue property.
# FALLBACK if compute nodes cannot open TCP to each other: submit a single
# 8-node job with sbatch/train_arm10k.sbatch semantics and wait in the queue.
#
# Each holder claims exactly one (arm, node_rank) slot. With 16 holders both
# arms train at once; with fewer, the second arm starts as slots free up.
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
mkdir -p "$TF_TRAIN_OUT" "$TF_CTRL/claims" "$TF_LOG"

# --- refuse to train on an incomplete or wrongly-tagged LMDB ---------------
# A TF recording has exactly one GT-action chain per window, so the check is
# that every window key holds exactly one file, and that the files carry both
# tags. A stray extra variant would mean synthetic actions leaked in; a missing
# tag would mean committed-context files are in this root.
INCOMPLETE=$("$TF_PY" - "$TF_LMDB_OUT" <<'PYCHK'
import collections, glob, os, re, sys, torch
g = collections.Counter()
files = glob.glob(os.path.join(sys.argv[1], "*.pt"))
for f in files:
    m = re.match(r"(.+_o\d{5})_([A-Za-z0-9]+)\.pt$", os.path.basename(f))
    if m:
        g[m.group(1)] += 1
bad = [k for k, n in g.items() if n != 1]
for k in bad[:5]:
    print(f"  unexpected variant count: {k} has {g[k]}, want 1", file=sys.stderr)
for f in sorted(files)[:20]:
    d = torch.load(f, map_location="cpu", weights_only=False)
    if d.get("context") != "gt" or d.get("actions") != "gt":
        print(f"  wrong tags in {os.path.basename(f)}: context={d.get('context')} "
              f"actions={d.get('actions')}", file=sys.stderr)
        bad.append(f)
print(len(bad) if files else 1)
PYCHK
)
if [ "${INCOMPLETE:-1}" != "0" ]; then
  echo "REFUSING TO TRAIN: $INCOMPLETE problem(s) in $TF_LMDB_OUT (see above)."
  echo "Re-post cmd_record.sh (bump RUN_ID) until this reports 0."
  exit 1
fi

# --- claim one (arm, rank) slot --------------------------------------------
ARM=""; RANK=""
for a in tf10k tfkl10k; do
  [ -f "$TF_CTRL/claims/train_$a.done" ] && continue
  for r in $(seq 0 $((TF_TRAIN_NODES - 1))); do
    if mkdir "$TF_CTRL/claims/train_${a}_r${r}" 2>/dev/null; then
      ARM=$a; RANK=$r; break 2
    fi
  done
done
[ -z "$ARM" ] && { echo "no unclaimed training slot; idling"; exit 0; }
echo "[train] $ARM node_rank=$RANK on $(hostname) at $(date -Is)"

# --- rendezvous -------------------------------------------------------------
# Port is derived from the arm name so the two arms never collide.
case "$ARM" in tf10k) PORT=29511;; tfkl10k) PORT=29512;; esac
MASTER_FILE="$TF_CTRL/master_${ARM}"
if [ "$RANK" = "0" ]; then
  echo "$(hostname)" > "$MASTER_FILE.tmp" && mv "$MASTER_FILE.tmp" "$MASTER_FILE"
  MASTER=$(hostname)
else
  for _ in $(seq 1 180); do              # up to 30 min for rank 0 to appear
    [ -s "$MASTER_FILE" ] && break
    [ -f "$TF_CTRL/STOP" ] && exit 0
    sleep 10
  done
  MASTER=$(cat "$MASTER_FILE" 2>/dev/null)
  [ -z "$MASTER" ] && { echo "[train] rank0 never published; releasing slot"
                        rmdir "$TF_CTRL/claims/train_${ARM}_r${RANK}" 2>/dev/null
                        exit 1; }
fi
echo "[train] rendezvous ${MASTER}:${PORT} nnodes=${TF_TRAIN_NODES}"

export PYTHONPATH="$TF_CODE:$TF_CODE/action-forcing"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export AF_SNAPSHOT_STEPS="0,15,18,19,-1" AF_EVAL_STEPS=20
export TOTAL_STEPS=500 SAVE_EVERY=100
export TF_LMDB_ROOT="$TF_LMDB_OUT"
export LAUNCHER="torchrun --nnodes=${TF_TRAIN_NODES} --nproc_per_node=${TF_GPUS_PER_NODE} \
  --node_rank=${RANK} --rdzv_id=tf_${ARM} --rdzv_backend=c10d \
  --rdzv_endpoint=${MASTER}:${PORT}"

bash "$TF_CODE/sbatch/tf_arm_driver.sh" "$ARM" >>"$TF_LOG/train_${ARM}_r${RANK}.log" 2>&1
rc=$?
echo "[train] $ARM rank $RANK exited rc=$rc"
# Only rank 0 marks the arm done; a failed rank frees its own slot so a bump
# can re-fill it without the arm being mistaken for complete.
if [ "$rc" -eq 0 ] && [ "$RANK" = "0" ]; then
  touch "$TF_CTRL/claims/train_${ARM}.done"
elif [ "$rc" -ne 0 ]; then
  rmdir "$TF_CTRL/claims/train_${ARM}_r${RANK}" 2>/dev/null
fi
exit $rc
