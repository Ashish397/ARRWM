#!/bin/bash
# Four step-800 ablation checkpoints on the 32-context panel, same schedule, seed and steer as the flagship (ours_ms075).
# Order: Gaussian, no TN, no CARN, MSE ODE. Skips finished videos. STOP marker: out/gen32_STOP_abl (or gen32_STOP_all).
# usage: WAIT_PID=<pid> queue_dec21d.sh
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; B=/home/ashish/ARRWM_data/panel64_candidates_dec19; M=$P/out/queue_gen32
CK=/home/ashish/ARRWM_data/abl_eval_dec18/ckpt; LOG=$P/out/gen32_local.log
I32=/home/ashish/ARRWM/analysis/panel32_v3/seed_bundles_local/panel32_seed_bundles.json; IX=$B/gen32/extra_bundle_seoul/panel32_plus_extra_seed_bundles.json
[ -n "$WAIT_PID" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 10; done
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $LOG; }
CTX=$(awk '{print $NF}' $B/gen32/code/contexts32.txt)
for arm in gauss notn nocarn mseode; do
  ck=$CK/${arm}_s800.lean.pt; [ $arm = mseode ] && ck=$CK/mseode_b4_s800.lean.pt
  n=0; for c in $CTX; do n=$((n+1))
    [ -e $P/out/gen32_STOP_abl ] || [ -e $P/out/gen32_STOP_all ] && { say "abl STOP file present"; exit 0; }
    v=$P/out/abl_$arm/abl_${arm}_${c}_S.mp4; [ -s $v ] && continue
    idx=$I32; [ $c = sekai-seoul ] && idx=$IX
    OURS_MS=0.75 $P/capped.sh 56G $M/mem_abl.txt bash $P/run_ours_abl.sh $ck $arm $idx $c > $M/last_abl.txt 2>&1
    if [ -s $v ]; then say "abl_$arm $c OK $(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 $v 2>/dev/null) [$n]"
    else say "abl_$arm $c FAIL $(tail -2 $P/out/abl_$arm/log_$c.txt 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; fi
  done
done
say QUEUE_DEC21D_DONE
