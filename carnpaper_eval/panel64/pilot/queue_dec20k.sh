#!/bin/bash
# YUME paired check asked for by the reviewer: release-default per-image caption (captioner) vs the fixed sentence, same 4 pilot contexts, same
# schedule and seed 43; only the scene description differs. Fixed-sentence arm already exists (verify_yume_p1video.csv).
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_dec20; PYF=/home/ashish/miniconda3/envs/flash/bin/python
S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"
while kill -0 $WAIT_PID 2>/dev/null; do sleep 10; done
$P/capped.sh 40G $M/mem_yumecap.txt bash $P/run_yume_cap.sh capAB $S 2>&1 | grep -E "PILOT|CAPPED" | cut -c1-220
grep -h "^CAPTION" $P/out/yume_capAB/log_caption_*.txt | cut -c1-700
a=""; for c in $S; do [ -e $P/out/yume_capAB/yume_${c}_S.mp4 ] && a="$a yume_captioner:$c:$P/out/yume_capAB/yume_${c}_S.mp4:0"; done
$P/capped.sh 24G $M/mem_k1.txt $PYF $P/turn_readout.py $P/out/verify_yume_capAB.csv $a 2>&1 | grep -v Warn | tail -1
$PYF $P/follow_count.py $P/out/verify_yume_capAB.csv $P/out/verify_yume_p1video.csv | grep yume
$PYF $P/ab_cmd_table.py $P/out/verify_yume_capAB.csv $P/out/verify_yume_p1video.csv
echo QUEUE_DEC20K_DONE
