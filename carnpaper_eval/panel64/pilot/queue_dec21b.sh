#!/bin/bash
# Our model on sekai-seoul (the replacement for the night clip): build its seed bundle the same way as the panel32 bundles, then one 60-s rollout.
# usage: WAIT_PID=<pid> queue_dec21b.sh
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; B=/home/ashish/ARRWM_data/panel64_candidates_dec19; M=$P/out/queue_gen32
PY=/home/ashish/miniconda3/envs/flash/bin/python; X=$B/gen32/extra_bundle_seoul; LOG=$P/out/gen32_local.log
[ -n "$WAIT_PID" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 10; done
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $LOG; }
[ -e $P/out/gen32_STOP_all ] && { say "ours sekai-seoul STOP file present"; exit 0; }
[ -s $X/panel32_plus_extra_seed_bundles.json ] || $P/capped.sh 40G $M/mem_bundle.txt $PY $P/build_extra_bundle.py sekai-seoul Sekai $B/seeds_new/sekai-seoul/source33_sekai-seoul.avi $X 2>&1 | grep -E "EXTRA_BUNDLE|Error|CAPPED" | cut -c1-400
[ -s $X/panel32_plus_extra_seed_bundles.json ] || { say "ours sekai-seoul BUNDLE_FAIL"; exit 1; }
v=$P/out/ours_ms075/ours_sekai-seoul_S.mp4
[ -s $v ] || OURS_MS=0.75 $P/capped.sh 56G $M/mem_ours.txt bash $P/run_ours_extra.sh $X/panel32_plus_extra_seed_bundles.json ms075 sekai-seoul > $M/last_ours_seoul.txt 2>&1
if [ -s $v ]; then say "ours sekai-seoul OK $(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 $v 2>/dev/null)"; else say "ours sekai-seoul FAIL $(tail -2 $M/last_ours_seoul.txt | tr '\n' ' ' | cut -c1-200)"; fi
say QUEUE_DEC21B_DONE
