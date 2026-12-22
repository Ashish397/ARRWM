#!/bin/bash
# The body every holder runs: poll the control dir, execute whatever work is
# currently posted, never exit on failure, never give the allocation back until
# told to.
#
# Trigger: the holder re-runs the posted command whenever the SHA of
# (command.sh + RUN_ID) changes. So there are two ways to make the fleet act:
#   * post different work      -> cp cmd_record.sh $TF_CTRL/command.sh
#   * re-run the same work     -> date +%s%N > $TF_CTRL/RUN_ID     ("bump")
# The second is what you use after fixing a bug: edit the code, bump, and every
# holder re-runs immediately without requeuing.
set -uo pipefail
HERE=${TF_SCRIPTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
# EXPORT, not just set: the posted command runs from a snapshot in $TF_RUN
# and resolves tf_env.sh through this variable. Without it every command
# fails on an unbound variable while the holder keeps the node.
export TF_SCRIPTS="$HERE"
source "$HERE/tf_env.sh" || { echo "FATAL: cannot source $HERE/tf_env.sh"; exit 1; }
mkdir -p "$TF_CTRL" "$TF_RUN" "$TF_LOG" "$TF_CTRL/claims"
JID=${SLURM_JOB_ID:-local$$}
LAST=""

echo "[loop $JID] polling $TF_CTRL/command.sh every 20s"
while true; do
  if [ -f "$TF_CTRL/STOP" ]; then
    echo "[loop $JID] STOP present at $(date -Is); releasing allocation"
    exit 0
  fi
  if [ -f "$TF_CTRL/command.sh" ]; then
    GEN=$( { cat "$TF_CTRL/command.sh"; cat "$TF_CTRL/RUN_ID" 2>/dev/null; } \
           | sha256sum | cut -c1-16 )
    if [ "$GEN" != "$LAST" ]; then
      # Snapshot before running: an edit mid-run must not half-apply.
      SNAP="$TF_RUN/cmd_${GEN}_${JID}.sh"
      cp "$TF_CTRL/command.sh" "$SNAP"
      echo "[loop $JID] === running $GEN at $(date -Is) ==="
      # A command failure is expected during smoke. Log it and keep the node.
      ( set -x; TF_HOLDER_JOBID="$JID" bash "$SNAP" ) \
        >>"$TF_LOG/work_${JID}_${GEN}.log" 2>&1
      rc=$?
      echo "[loop $JID] === $GEN exited rc=$rc at $(date -Is) ==="
      if [ "$rc" -ne 0 ]; then
        echo "[loop $JID] FAILED. Holder RETAINED. Fix the code, then:"
        echo "[loop $JID]   date +%s%N > $TF_CTRL/RUN_ID"
        echo "[loop $JID] log: $TF_LOG/work_${JID}_${GEN}.log"
      fi
      LAST="$GEN"
    fi
  fi
  sleep 20
done
