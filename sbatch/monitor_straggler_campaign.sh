#!/bin/bash
# Poll final ODE/stationary checkpoints, cancel their holder/allocation only
# after the final save is complete, and emit durable alarm markers for the
# collapse-review/render follow-up.
set -u

ROOT=/scratch/u6qf/as1748.u6qf/ARRWM_straggler
ARR=$ROOT/ARRWM
STATE=$ROOT/_logs/straggler_campaign
EVENTS=$STATE/events.log
mkdir -p "$STATE"
touch "$EVENTS"

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$EVENTS"; }
trap 'rc=$?; log "MONITOR_EXIT pid=$$ rc=$rc line=${BASH_LINENO[0]:-unknown} remaining=${remaining:-unset}"' EXIT

# tag|job|checkpoint|minimum_bytes|saved-log-pattern
TARGETS=(
  "ode_kl_1action|6587760|$ARR/logs/ode14e_straggler/run_rollkl10k1a_strict1/action_ode_step0000500.pt|5000000000|Saved checkpoint to .*action_ode_step0000500.pt"
  "ode_mse_1action|6587761|$ARR/logs/ode14e_straggler/run_roll10k1a_strict1/action_ode_step0000500.pt|5000000000|Saved checkpoint to .*action_ode_step0000500.pt"
  "stat_m1_mean|6588265|$ARR/logs/dmd10k_phase3_stationary_definitive_8n_basev2_stat_mean_only_gbs32_1509/dmd10k_phase3_stationary_definitive_8n_basev2_stat_mean_only_gbs32_1509_j6588265/phase1_step0000200.pt|17000000000|Saved checkpoint.*phase1_step0000200.pt"
  "stat_m2_tv|6589072|$ARR/logs/dmd10k_phase3_stationary_definitive_8n_basev2_stat_nonmean_only_gbs32_1509/dmd10k_phase3_stationary_definitive_8n_basev2_stat_nonmean_only_gbs32_1509_j6589072/phase1_step0000200.pt|17000000000|Saved checkpoint.*phase1_step0000200.pt"
  "stat_no_carn|6590161|$ARR/logs/dmd10k_phase3_stationary_definitive_8n_basev2_no_carn_gbs32_1609/dmd10k_phase3_stationary_definitive_8n_basev2_no_carn_gbs32_1609_j6590161/phase1_step0000200.pt|17000000000|Saved checkpoint.*phase1_step0000200.pt"
)

declare -A DONE
for spec in "${TARGETS[@]}"; do
  IFS='|' read -r tag _ _ _ _ <<< "$spec"
  if [ -f "$STATE/$tag.done" ]; then DONE[$tag]=1; else DONE[$tag]=0; fi
done

log "MONITOR_START pid=$$ targets=${#TARGETS[@]}"
while :; do
  remaining=0
  for spec in "${TARGETS[@]}"; do
    IFS='|' read -r tag job ckpt min_bytes pattern <<< "$spec"
    [ "${DONE[$tag]}" -eq 1 ] && continue
    remaining=$((remaining + 1))

    if [ -f "$ckpt" ]; then
      size1=$(stat -c %s "$ckpt" 2>/dev/null || echo 0)
      age=$(( $(date +%s) - $(stat -c %Y "$ckpt" 2>/dev/null || date +%s) ))
      if [ "$size1" -ge "$min_bytes" ] && [ "$age" -ge 45 ]; then
        sleep 15
        size2=$(stat -c %s "$ckpt" 2>/dev/null || echo 0)
        if [ "$size1" -eq "$size2" ]; then
          # The stable, full-sized final file is the authoritative gate. The
          # log pattern is recorded for audit but is not required because a
          # holder can buffer output after torch.save has completed.
          loghit=0
          # Search only this job's two possible logs. A recursive grep over
          # the multi-terabyte experiment tree can block the cancellation
          # path for minutes after the checkpoint is already stable.
          grep -qsE "$pattern" \
            "$ROOT/_logs/holders/"*_${job}.err \
            "$ARR/logs/p3def8n_${job}.err" 2>/dev/null && loghit=1
          touch "$STATE/$tag.ready_for_followup"
          squeue -h -j "$job" >/dev/null 2>&1 && scancel "$job" || true
          printf '%s\n' "$ckpt" > "$STATE/$tag.checkpoint"
          touch "$STATE/$tag.done"
          DONE[$tag]=1
          remaining=$((remaining - 1))
          log "CHECKPOINT_READY tag=$tag job=$job bytes=$size2 loghit=$loghit allocation_cancelled=1 checkpoint=$ckpt"
          continue
        fi
      fi
    fi

    state=$(sacct -X -j "$job" -n -P -o State 2>/dev/null | head -1 | cut -d' ' -f1)
    case "$state" in
      FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*)
        log "ALERT_TERMINAL_WITHOUT_CHECKPOINT tag=$tag job=$job state=$state checkpoint=$ckpt"
        touch "$STATE/$tag.terminal_without_checkpoint"
        touch "$STATE/$tag.done"
        DONE[$tag]=1
        remaining=$((remaining - 1))
        ;;
    esac
  done

  # Render an eight-direction diagnostic as soon as each stationary is safely
  # on disk.  This is intentionally separate from rolling submission: a human
  # collapse review of these videos is the rolling gate.
  for eval_spec in \
    "stat_m1_mean|stationary_m1_mean_s200" \
    "stat_m2_tv|stationary_m2_tv_s200" \
    "stat_no_carn|stationary_no_carn_s200"; do
    IFS='|' read -r tag run <<< "$eval_spec"
    if [ -f "$STATE/$tag.ready_for_followup" ] && [ ! -f "$STATE/$tag.eval_submitted" ]; then
      ckpt=$(cat "$STATE/$tag.checkpoint")
      jid=$(cd "$ARR" && sbatch --parsable \
        --export=ALL,EVAL_RUN="$run",EVAL_CKPT="$ckpt" \
        sbatch/render_stationary_multidir.sbatch)
      printf '%s\n' "$jid" > "$STATE/$tag.eval_job"
      touch "$STATE/$tag.eval_submitted"
      log "EVAL_SUBMITTED tag=$tag eval_job=$jid run=$run"
    fi
  done

  # The two ODE objectives share one four-GPU comparison job.  It starts only
  # once both one-action finals and both transferred 9-action controls exist.
  ode_followup_pending=0
  if [ -f "$STATE/ode_kl_1action.ready_for_followup" ] && \
     [ -f "$STATE/ode_mse_1action.ready_for_followup" ] && \
     [ ! -f "$STATE/ode_compare.eval_submitted" ]; then
    mse9=$ARR/logs/ode14e_pilot/run3_flip2_rollmse910k/action_ode_step0000500.pt
    kl9=$ARR/logs/ode14e_pilot/run3_flip2_rollkl910k/action_ode_step0000500.pt
    if [ "$(stat -c %s "$mse9" 2>/dev/null || echo 0)" -ge 5000000000 ] && \
       [ "$(stat -c %s "$kl9" 2>/dev/null || echo 0)" -ge 5000000000 ]; then
      jid=$(cd "$ARR" && sbatch --parsable sbatch/render_ode_oneaction_comparison.sbatch)
      printf '%s\n' "$jid" > "$STATE/ode_compare.eval_job"
      touch "$STATE/ode_compare.eval_submitted"
      log "EVAL_SUBMITTED tag=ode_compare eval_job=$jid"
    else
      ode_followup_pending=1
    fi
  fi

  [ "$remaining" -eq 0 ] && [ "$ode_followup_pending" -eq 0 ] && break
  sleep 30
done
log "MONITOR_COMPLETE"
