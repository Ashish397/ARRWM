#!/bin/bash
# ONE stall watcher for all ARRWM Isambard jobs (replaces stall_watch_tn_dec05.sh / stall_watch_dec03.sh, 2026-12-07).
# Rule (user): "If they freeze for more than 15 minutes then cancel them".
#
# Job list: ~/ARRWM/iclr/isb_watch_jobs.txt, re-read every poll. One line per job:
#     <jobid> <cancel|alert> [extra_dir ...]
# Log locations come from SLURM ITSELF (scontrol StdOut/StdErr of the job), plus any extra_dir listed (newest file
# write anywhere under it counts). Nothing is guessed from folder conventions.
# Safety: a job is cancelled ONLY if (mode=cancel) AND it has run > GRACE AND at least one of its log files EXISTS
# AND the newest write among them is older than LIMIT. If no log file can be found, it is reported as NO_LOGS and
# never cancelled. Jobs that are no longer pending/running are dropped from the list automatically.
#   setsid nohup bash isb_watch.sh >> ~/ARRWM/iclr/isb_watch.log 2>&1 < /dev/null &
H=as1748.u6ye@u6ye.aip2.isambard
LIST=${LIST:-$HOME/ARRWM/iclr/isb_watch_jobs.txt}
LIMIT=900      # 15 minutes without a write
GRACE=600      # ignore the first 10 minutes after start
log() { echo "$(date '+%F %T') $*"; }
touch "$LIST"
log "isb_watch start (pid $$), list=$LIST"
declare -A said
while :; do
  lines=$(grep -E '^[0-9]+ (cancel|alert)' "$LIST")
  if [ -z "$lines" ]; then sleep 120; continue; fi
  remote=$(printf '%s\n' "$lines" | timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=20 $H 'now=$(date +%s)
    while read -r id mode extra; do
      st=$(squeue -h -j "$id" -o %T 2>/dev/null)
      if [ -z "$st" ]; then echo "GONE $id"; continue; fi
      if [ "$st" != RUNNING ]; then echo "WAIT $id $st"; continue; fi
      start=$(squeue -h -j "$id" -o %S); el=$(( now - $(date -d "$start" +%s) ))
      info=$(scontrol show job "$id" -o)
      out=$(echo "$info" | grep -oE "StdOut=[^ ]+" | cut -d= -f2-); err=$(echo "$info" | grep -oE "StdErr=[^ ]+" | cut -d= -f2-)
      files=""; for f in "$out" "$err"; do [ -n "$f" ] && [ -f "$f" ] && files="$files $f"; done
      newest=$(stat -c %Y $files 2>/dev/null | sort -n | tail -1)
      for d in $extra; do
        [ -d "$d" ] || continue
        t=$(find "$d" -type f -printf "%T@\n" 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
        [ -n "$t" ] && { files="$files $d"; [ -z "$newest" ] || [ "$t" -gt "$newest" ] && newest=$t; }
      done
      if [ -z "$files" ] || [ -z "$newest" ]; then echo "RUN $id $mode $el NOLOGS"; continue; fi
      echo "RUN $id $mode $el $(( now - newest ))"
    done; echo END' 2>/dev/null)
  if ! echo "$remote" | grep -q '^END$'; then log "poll failed (ssh?)"; sleep 120; continue; fi
  while read -r kind id a b c; do
    case "$kind" in
      GONE) log "job $id no longer queued/running: removed from list"
            sed -i "/^$id /d" "$LIST"; unset "said[$id]" ;;
      WAIT) ;;
      RUN)  mode=$a el=$b age=$c
            if [ "$age" = NOLOGS ]; then
              [ -n "${said[$id]}" ] || { log "ALERT job $id: running ${el}s but NO log file found - not cancelling, check it"; said[$id]=1; }
            elif [ "$el" -gt "$GRACE" ] && [ "$age" -gt "$LIMIT" ]; then
              if [ "$mode" = cancel ]; then
                log "STALL_CANCEL job $id: no log write for $((age/60)) min (running $((el/60)) min) - scancel"
                timeout 60 ssh -o BatchMode=yes $H "scancel $id" < /dev/null; sed -i "/^$id /d" "$LIST"
              else
                log "STALL_SUSPECT job $id: no log write for $((age/60)) min (alert-only)"
              fi
            fi ;;
    esac
  done <<< "$(echo "$remote" | grep -v '^END$')"
  sleep 120
done
