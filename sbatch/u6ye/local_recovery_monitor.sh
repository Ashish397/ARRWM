#!/bin/bash
# Local durable 30-minute watcher. When u6ye returns it syncs only the audited
# campaign files, resumes/submits ODE evaluation, and submits the DMD 2x2 DAG.
set -u

LOCAL_ROOT=${LOCAL_ROOT:-/home/ashish/ARRWM}
REMOTE_HOST=${REMOTE_HOST:-u6ye.aip2.isambard}
REMOTE_CODE=${REMOTE_CODE:-/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM}
REMOTE_EVAL=${REMOTE_EVAL:-/projects/u6ye/u6qf/ode14e_straggler/eval_step500_panel32}
REMOTE_REELS=${REMOTE_REELS:-/projects/u6ye/u6qf/panel32_v3_stage/eval_step500/figures/reels_fr_all32}
INTERVAL_SECONDS=${INTERVAL_SECONDS:-1800}
LOG=${MONITOR_LOG:-$LOCAL_ROOT/logs/u6ye_recovery_monitor.log}
LOCK=${MONITOR_LOCK:-$LOCAL_ROOT/logs/u6ye_recovery_monitor.lock}
FILES=$LOCAL_ROOT/sbatch/u6ye/recovery_sync_files.txt
LOCAL_EVAL_INBOX=${LOCAL_EVAL_INBOX:-$LOCAL_ROOT/analysis/ode_step500_u6ye}
LOCAL_REELS=${LOCAL_REELS:-$LOCAL_ROOT/iclr/Figures/rollout_reels_all32}
mkdir -p "$LOCAL_ROOT/logs"

if ! mkdir "$LOCK" 2>/dev/null; then
  echo "monitor already running or stale lock exists: $LOCK" >&2
  exit 1
fi
cleanup() { rmdir "$LOCK" 2>/dev/null || true; }
stop() { cleanup; exit 0; }
trap cleanup EXIT
trap stop INT TERM

log() { printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }

while :; do
  log "polling $REMOTE_HOST"
  if timeout 20s ssh -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE_HOST" \
      "test -d '$REMOTE_CODE' && command -v sbatch >/dev/null"; then
    log 'u6ye reachable; syncing audited launch/evaluation files'
    if rsync -az --relative --files-from="$FILES" \
        "$LOCAL_ROOT/./" "$REMOTE_HOST:$REMOTE_CODE/" >>"$LOG" 2>&1; then
      ssh "$REMOTE_HOST" "chmod +x '$REMOTE_CODE'/sbatch/u6ye/*.sh '$REMOTE_CODE'/sbatch/u6ye/*.sbatch '$REMOTE_CODE'/sbatch/carncommit_long.sbatch '$REMOTE_CODE'/sbatch/u6qf/run_phase3_*definitive*.sbatch" >>"$LOG" 2>&1 || true

      log 'checking/submitting KL1a and MSE1a step-500 evaluation'
      ssh "$REMOTE_HOST" "bash '$REMOTE_CODE/sbatch/u6ye/submit_ode_step500_full.sh'" >>"$LOG" 2>&1 || \
        log 'ODE submission is not ready yet; will retry in 30 minutes'

      log 'checking/submitting the 64 forward/right comparison reels'
      ssh "$REMOTE_HOST" "bash '$REMOTE_CODE/sbatch/u6ye/submit_panel32_fr_reels.sh'" >>"$LOG" 2>&1 || \
        log 'reel submission is not ready yet; will retry in 30 minutes'

      reel_count=$(ssh "$REMOTE_HOST" \
        "find '$REMOTE_REELS' -maxdepth 1 -type f -name 'rollout_comparison_*_15s.png' 2>/dev/null | wc -l" \
        2>>"$LOG" || echo 0)
      if [ "$reel_count" -eq 64 ]; then
        mkdir -p "$LOCAL_REELS"
        if rsync -az --include='rollout_comparison_*_15s.png' --exclude='*' \
            "$REMOTE_HOST:$REMOTE_REELS/" "$LOCAL_REELS/" >>"$LOG" 2>&1; then
          local_reel_count=$(find "$LOCAL_REELS" -maxdepth 1 -type f \
            -name 'rollout_comparison_*_15s.png' | wc -l)
          log "forward/right reels mirrored locally count=$local_reel_count output=$LOCAL_REELS"
        else
          log 'reel mirror failed; will retry in 30 minutes'
        fi
      fi

      log 'resolving u6ye DMD assets and checking/submitting the 2x2 DAG'
      if ssh "$REMOTE_HOST" "bash '$REMOTE_CODE/sbatch/u6ye/resolve_dmd_kl1a_2x2_assets.sh' && bash '$REMOTE_CODE/sbatch/u6ye/submit_dmd_kl1a_2x2.sh'" >>"$LOG" 2>&1; then
        log 'DMD stationary and dependent rolling jobs are recorded/submitted'
      else
        log 'DMD assets or preflight are incomplete; will retry in 30 minutes'
      fi

      log 'current u6ye jobs:'
      ssh "$REMOTE_HOST" "squeue -u \"\$USER\" -o '%.20i %.12T %.34j %.10M %.10l %.4D %R'" >>"$LOG" 2>&1 || true

      # Pull only compact review artefacts as soon as the scoring DAG reaches
      # its human-adjudication gate. Source videos stay on u6ye.
      if ssh "$REMOTE_HOST" "test -s '$REMOTE_EVAL/logs/PRE_ADJUDICATION_COMPLETE'"; then
        mkdir -p "$LOCAL_EVAL_INBOX"
        if rsync -az --prune-empty-dirs \
            --include='/logs/' \
            --include='/logs/adjudication_required.txt' \
            --include='/candidate_video_manifest.csv' \
            --include='/conjuration_v2_audit/' \
            --include='/conjuration_v2_audit/conjuration_v2_adjudication.csv' \
            --include='/conjuration_v2_audit/conjuration_v2_adjudication.csv.merge.json' \
            --include='/conjuration_v2_audit/review/***' \
            --include='/conjuration_v2_full_window/' \
            --include='/conjuration_v2_full_window/human_hand_adjudication.csv' \
            --include='/conjuration_v2_full_window/full_window_scores.csv' \
            --include='/conjuration_v2_full_window/merge.json' \
            --include='/conjuration_v2_full_window/evidence/***' \
            --include='/long_relocation/' \
            --include='/long_relocation/long_relocation_dense.csv' \
            --include='/long_relocation/audit/candidates/***' \
            --exclude='*' "$REMOTE_HOST:$REMOTE_EVAL/" "$LOCAL_EVAL_INBOX/" \
            >>"$LOG" 2>&1; then
          log "ODE review artefacts available at $LOCAL_EVAL_INBOX"
        else
          log 'ODE review artefact pull failed; will retry in 30 minutes'
        fi
      fi

      # Once human review has been finalized remotely, mirror the compact
      # report and regenerated paper figures for the paper-update phase.
      if ssh "$REMOTE_HOST" "test -s '$REMOTE_EVAL/logs/EVALUATION_COMPLETE'"; then
        mkdir -p "$LOCAL_EVAL_INBOX/final"
        rsync -az --prune-empty-dirs \
          --include='/panel32_final_report.json' \
          --include='/panel32_final_report.md' \
          --include='/panel32_ode_observations.csv' \
          --include='/long_conjuration_events_adjudicated.csv' \
          --include='/long_relocation_events_adjudicated.csv' \
          --include='/panel32_ode_aggregate/***' \
          --include='/paper_figures/***' --exclude='*' \
          "$REMOTE_HOST:$REMOTE_EVAL/final/" "$LOCAL_EVAL_INBOX/final/" \
          >>"$LOG" 2>&1 || log 'final ODE result pull failed; will retry'
      fi
    else
      log 'sync failed; no submission attempted'
    fi
  else
    log 'u6ye still unavailable'
  fi
  sleep "$INTERVAL_SECONDS"
done
