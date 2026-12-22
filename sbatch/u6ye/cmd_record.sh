#!/bin/bash
# POST THIS AFTER THE SMOKE PASSES. Every holder runs this; each of its four
# GPUs claims unclaimed window shards until the pool is exhausted, then the
# holder goes back to idling (still holding the node).
#
# Claiming is a mkdir race on the shared FS -- atomic, no lock daemon, and a
# crashed worker simply leaves its shard claimed-but-unfinished, which the
# .done marker distinguishes. Re-post (bump RUN_ID) to retry stragglers:
# per-file existence checks make every shard resumable.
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
cd "$TF_CODE"
mkdir -p "$TF_LMDB_OUT" "$TF_CTRL/claims" "$TF_LOG"

# Stage the 5 GB teacher to node-local disk once, as every other u6ye job does
# (ode_step500_stage_node.sh). Four workers per node x 32 nodes reading it off
# the project FS at pass start is ~640 GB of concurrent reads.
STAGE=/tmp/arrwm_tf_${SLURM_JOB_ID:-$$}
mkdir -p "$STAGE"
if [ ! -f "$STAGE/.ready" ]; then
  cp --reflink=auto "$TF_TEACHER_CKPT" "$STAGE/teacher.pt" \
    && [ "$(stat -c %s "$STAGE/teacher.pt")" -eq "$(stat -c %s "$TF_TEACHER_CKPT")" ] \
    && touch "$STAGE/.ready"
fi
CKPT_USE="$TF_TEACHER_CKPT"
[ -f "$STAGE/.ready" ] && CKPT_USE="$STAGE/teacher.pt"

# STALE-PROCESS KILL. Recorder processes leak between shards (a worker starts a
# fresh python per shard; if a previous one lingers it keeps several GB of VRAM).
# They accumulate until a GPU is full and every new shard OOMs while holding only
# ~3 GB itself -- which is exactly the observed failure: 91 GB held by others.
# A newly posted command means no recorder from a previous generation is
# legitimate, so clear them before starting workers.
_stale=$(pgrep -f gen_lmdb_14e_tf.py 2>/dev/null | wc -l)
if [ "$_stale" -gt 0 ]; then
  pkill -f gen_lmdb_14e_tf.py 2>/dev/null
  sleep 5
  pkill -9 -f gen_lmdb_14e_tf.py 2>/dev/null
  echo "[cleanup] killed $_stale stale recorder process(es) on $(hostname)"
fi

# SELF-HEALING SWEEP. A worker can die between claiming a shard and finishing
# it (node OOM, a cancelled overlapping step, a killed holder), leaving the
# claim dir with no .done. Those shards are then invisible to every other
# worker, and once all 1024 are claimed every worker exits and the pass stalls
# short of the pool. One holder sweeps unresolved claims on entry so a re-post
# always reclaims abandoned work; recording is resumable per file, so
# re-running a partially done shard costs only the windows it already wrote.
if mkdir "$TF_CTRL/claims/_sweep" 2>/dev/null; then
  swept=0
  for d in "$TF_CTRL"/claims/[0-9]*; do
    [ -d "$d" ] || continue
    s=$(basename "$d")
    [ -f "$TF_CTRL/claims/$s.done" ] && continue
    rm -rf "$d" "$TF_CTRL/claims/$s.fail" 2>/dev/null && swept=$((swept+1))
  done
  echo "[sweep] released $swept unresolved shard claims on $(hostname)"
  rmdir "$TF_CTRL/claims/_sweep" 2>/dev/null
else
  # Another holder is sweeping; wait for it so we do not claim mid-sweep.
  for _ in $(seq 1 30); do [ -d "$TF_CTRL/claims/_sweep" ] || break; sleep 2; done
fi

worker() {
  local gpu=$1
  # Random start offset: 128 workers all scanning from shard 0 is a metadata
  # stampede on one directory.
  local off=$(( (RANDOM * 32768 + RANDOM) % TF_NSHARDS ))
  while true; do
    [ -f "$TF_CTRL/STOP" ] && return 0
    local got=""
    for i in $(seq 0 $((TF_NSHARDS - 1))); do
      local s=$(( (off + i) % TF_NSHARDS ))
      [ -f "$TF_CTRL/claims/$s.done" ] && continue
      [ -d "$TF_CTRL/claims/$s" ] && continue
      if mkdir "$TF_CTRL/claims/$s" 2>/dev/null; then got=$s; break; fi
    done
    [ -z "$got" ] && { echo "[gpu$gpu] no unclaimed shards left"; return 0; }
    echo "[gpu$gpu] shard $got start $(date -Is)"
    CUDA_VISIBLE_DEVICES=$gpu \
    PYTHONPATH="$TF_CODE:$TF_CODE/action-forcing" \
    GL_ARR="$TF_CODE" GL_CONFIG="$TF_TEACHER_CFG" GL_CKPT="$CKPT_USE" \
    GL_POOL="$TF_POOL" GL_MANIFEST="$TF_MANIFEST" GL_OUT="$TF_LMDB_OUT" \
    GL_MOTION_ROOT="$TF_MOTION_ROOT" GL_ENCODED_ROOT="$TF_ZARR_ROOT" GL_CAPTION_ROOT="$TF_CAPTION_ROOT" GL_TRAIN_WINDOWS="$TF_POOL" GL_WAN_ROOT="${TF_ROOT}/runtime" GL_FRAMES="${TF_FRAMES:-27}" GL_STEPS=20 \
    GL_SHARD=$got GL_NSHARDS="$TF_NSHARDS" \
    "$TF_PY" gen_lmdb_14e_tf.py \
      >>"$TF_LOG/record_s${got}.log" 2>&1 \
      && touch "$TF_CTRL/claims/$got.done" \
      || { echo "[gpu$gpu] shard $got FAILED"; touch "$TF_CTRL/claims/$got.fail"; RC=1; }
    # NOTE: the claim dir is deliberately NOT removed on failure. Un-claiming
    # would make this the lowest unclaimed shard again, and the same worker
    # would re-take it immediately -- a tight retry loop pinning every GPU on a
    # deterministic failure. Retry is free after a fix: bump RUN_ID, and the
    # per-file existence check resumes each shard where it stopped. Sweep
    # stale claims first with:
    #   for d in $TF_CTRL/claims/[0-9]*; do [ -f "$d.done" ] || rmdir "$d"; done
    echo "[gpu$gpu] shard $got end $(date -Is)"
  done
}

RC=0
PIDS=()
for g in $(seq 0 $((TF_GPUS_PER_NODE - 1))); do worker "$g" & PIDS+=($!); done
# A bare `wait` always returns 0, which would report success even if all four
# workers died.
for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
[ "$RC" -eq 0 ] && echo "RECORD PASS COMPLETE on $(hostname)" \
                || echo "RECORD PASS had FAILURES on $(hostname); see $TF_LOG"
exit $RC
