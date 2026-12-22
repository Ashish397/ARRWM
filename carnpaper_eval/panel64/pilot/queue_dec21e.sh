#!/bin/bash
# After the scorer's measuring job: the 2 fixed-sentence Yume videos missing from the Isambard set (same call as queue_dec21c),
# then resume the ablation queue (queue_dec21d skips finished videos).  usage: WAIT_PID=<pid> queue_dec21e.sh
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_gen32; LOG=$P/out/gen32_local.log
[ -n "$WAIT_PID" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 10; done
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $LOG; }
for c in sekai-yerevan spatialvid-sample22; do
  [ -e $P/out/gen32_STOP_yumefixed ] || [ -e $P/out/gen32_STOP_all ] && { say "yume fixed STOP file present"; exit 0; }
  v=$P/out/yume_fixed32/yume_${c}_S.mp4; [ -s $v ] && continue
  $P/capped.sh 40G $M/mem_yume.txt bash $P/run_yume_fixed.sh fixed32 $c > $M/last_yume_fixed.txt 2>&1
  if [ -s $v ]; then say "yume_fixed $c OK $(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 $v 2>/dev/null)"; else say "yume_fixed $c FAIL"; fi
done
rm -f $P/out/gen32_STOP_abl; say "resuming ablations"; bash $P/queue_dec21d.sh
