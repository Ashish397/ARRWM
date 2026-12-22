#!/bin/bash
# YUME regeneration with the release-default per-image caption (paper 1's production setup), 32 contexts, after the paired check (out/yume_capAB)
# showed the fixed sentence makes YUME lose its scene. Contexts already generated in the paired check are kept (same setup, same script).
# usage: WAIT_PID=<pid> queue_dec21a.sh      A file out/gen32_STOP_yume (or out/gen32_STOP_all) makes it skip from the next context on.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; B=/home/ashish/ARRWM_data/panel64_candidates_dec19; M=$P/out/queue_gen32; mkdir -p $M
LOG=$P/out/gen32_local.log; CTX=$(awk '{print $2}' $B/gen32/code/contexts32.txt)
[ -n "$WAIT_PID" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 10; done
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $LOG; }
n=0; say "MODEL yume(captioner) start"
for c in $CTX; do
  [ -e $P/out/gen32_STOP_yume ] || [ -e $P/out/gen32_STOP_all ] && { say "yume STOP file present, skipping rest"; break; }
  v=$P/out/yume_capAB/yume_${c}_S.mp4; [ -s $v ] || v=$P/out/yume_cap32/yume_${c}_S.mp4
  [ -s $v ] || $P/capped.sh 40G $M/mem_yume.txt bash $P/run_yume_cap.sh cap32 $c > $M/last_yume.txt 2>&1
  if [ -s $v ]; then n=$((n+1)); say "yume $c OK $(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 $v 2>/dev/null) [$n]"
  else say "yume $c FAIL $(tail -2 $M/last_yume.txt 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; fi
done; say "MODEL yume(captioner) done: $n of 32"; say QUEUE_DEC21A_DONE
