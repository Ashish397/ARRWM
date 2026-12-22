#!/bin/bash
# Stall watcher for the December ICLR jobs on Isambard (project u6ye).
# One gentle ssh every 2 minutes. For each of OUR jobs that is RUNNING and past its
# start-up grace, take the newest write time among that job's log/output files.
# Rule (user, relayed 2026-12-03): "If they freeze for more than 15 minutes then cancel them".
#   CANCEL jobs  : no write for 15 min -> scancel that job (one job = one run), marker written.
#   ALERT jobs   : no write for 15 min -> logged as STALL_SUSPECT only (their log cadence
#                  has never been measured, so a false cancel is possible).
# Healthy September DMD runs never went more than 3.4 min without a log line.
# Never touches any other job. Exits when none of the listed jobs is pending or running.
#
#   setsid nohup bash stall_watch_dec03.sh >> ~/ARRWM/iclr/isambard_watch_dec03.log 2>&1 < /dev/null &
#
# Usage: CANCEL_JOBS="id ..." ALERT_JOBS="id ..." bash stall_watch_dec03.sh
CANCEL_JOBS=${CANCEL_JOBS:?}
ALERT_JOBS=${ALERT_JOBS:-}
H=as1748.u6ye@u6ye.aip2.isambard
SSH="timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=20 $H"
LIMIT=900        # 15 minutes without a write
GRACE=600        # ignore the first 10 minutes after a job starts
C=/projects/u6ye/as1748.u6ye/iclr_dec
log() { echo "$(date '+%F %T') $*"; }
declare -A done_for
fails=0
log "watcher start: cancel-on-stall=[$CANCEL_JOBS] alert-only=[$ALERT_JOBS]"
while :; do
  ALL="$CANCEL_JOBS $ALERT_JOBS"
  ids=$(echo $ALL | tr ' ' ',')
  out=$($SSH "now=\$(date +%s); squeue -h -j $ids -o '%i %T %S' 2>/dev/null | while read id st start; do
      if [ \"\$st\" != RUNNING ]; then echo \"J \$id \$st 0 0\"; continue; fi
      el=\$(( now - \$(date -d \"\$start\" +%s) ))
      t=\$(stat -c %Y $C/dmd_mse/slurm/*_\${id}.out $C/dmd_mse/logs/*_j\${id}*.log $C/slurm/*_\${id}.out $C/slurm/*_\${id}.err 2>/dev/null | sort -n | tail -1)
      f=\$(find $C/teacher_4step $C/teacher_20step $C/scoring $C/smoke -type f -mmin -15 -print -quit 2>/dev/null)
      case \"\$id\" in ${EVAL_IDS_PATTERN:-__none__}) [ -n \"\$f\" ] && t=\$now ;; esac
      echo \"J \$id \$st \$el \$(( now - \${t:-0} ))\"
    done; echo END" < /dev/null 2>/dev/null)
  if ! echo "$out" | grep -q '^END$'; then
    fails=$((fails + 1)); log "poll failed ($fails in a row) - ssh or login certificate?"
    sleep 120; continue
  fi
  fails=0
  n=$(echo "$out" | grep -c '^J ')
  if [ "$n" -eq 0 ]; then log "none of the listed jobs is pending or running any more - watcher exits"; exit 0; fi
  while read -r tag id st el age; do
    [ "$tag" = J ] || continue
    [ "$st" = RUNNING ] || continue
    [ "$el" -ge "$GRACE" ] || continue
    if [ "$age" -ge "$LIMIT" ] && [ -z "${done_for[$id]:-}" ]; then
      done_for[$id]=1
      if echo " $CANCEL_JOBS " | grep -q " $id "; then
        $SSH "scancel $id; echo \"\$(date -u +%FT%TZ) job=$id cancelled by stall watcher: no log write for $((age / 60)) min (elapsed $((el / 60)) min)\" >> $C/STALL_CANCELLED.log" < /dev/null
        log "STALL_CANCELLED job $id: no write for $((age / 60)) min after $((el / 60)) min of running - scancel sent"
      else
        log "STALL_SUSPECT job $id: no write for $((age / 60)) min after $((el / 60)) min of running - NOT cancelled (alert-only job)"
      fi
    fi
  done <<< "$out"
  sleep 120
done
