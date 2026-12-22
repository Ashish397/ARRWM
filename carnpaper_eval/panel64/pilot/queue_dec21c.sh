#!/bin/bash
# YUME, fixed scene sentence, the 28 contexts that have no local fixed-sentence video (user decision 2026-12-21). The 4 pilot contexts already
# have one (same setup): out/isambard_calib/yume_p1video (3) and out/yume_p1video (frodobots-u31); they are linked into out/yume_fixed32.
# usage: WAIT_PID=<pid> queue_dec21c.sh      A file out/gen32_STOP_yumefixed (or out/gen32_STOP_all) makes it skip from the next context on.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; B=/home/ashish/ARRWM_data/panel64_candidates_dec19; M=$P/out/queue_gen32; mkdir -p $M
LOG=$P/out/gen32_local.log; CTX=$(awk '{print $2}' $B/gen32/code/contexts32.txt); O=$P/out/yume_fixed32; mkdir -p $O
[ -n "$WAIT_PID" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 10; done
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $LOG; }
for c in sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac; do [ -e $O/yume_${c}_S.mp4 ] || ln -s $P/out/isambard_calib/yume_p1video/yume_${c}_S.mp4 $O/yume_${c}_S.mp4; done
[ -e $O/yume_frodobots-u31_S.mp4 ] || ln -s "$(readlink -f $P/out/yume_p1video/yume_frodobots-u31_S.mp4)" $O/yume_frodobots-u31_S.mp4
n=0; say "MODEL yume(fixed sentence) start"
for c in $CTX; do
  [ -e $P/out/gen32_STOP_yumefixed ] || [ -e $P/out/gen32_STOP_all ] && { say "yume(fixed) STOP file present, skipping rest"; break; }
  v=$O/yume_${c}_S.mp4
  [ -s $v ] || $P/capped.sh 40G $M/mem_yume.txt bash $P/run_yume_fixed.sh fixed32 $c > $M/last_yume.txt 2>&1
  if [ -s $v ]; then n=$((n+1)); say "yume(fixed) $c OK $(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 $v 2>/dev/null) [$n]"
  else say "yume(fixed) $c FAIL $(tail -2 $M/last_yume.txt 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; fi
done; say "MODEL yume(fixed sentence) done: $n of 32"; say QUEUE_DEC21C_DONE
