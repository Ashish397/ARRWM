#!/bin/bash
# Local GPU queue after the Isambard hour: YUME fourth context, SANA-WM forward-speed screen, SANA-WM turn check. One job at a time, own capped scope each.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_dec20; D=$P/out/isambard_calib; PYF=/home/ashish/miniconda3/envs/flash/bin/python
echo "== YUME frodobots-u31 (paper-1 wording, aligned captions, 33 real start frames)"
YUME_SWAP=1 YUME_NO_FSDP=bf16 YUME_VOCAB=paper1 YUME_CAPTION_ALIGN=1 YUME_VIDEO_START=1 $P/capped.sh 40G $M/mem_yume.txt bash $P/run_pilot.sh yume p1video frodobots-u31 2>&1 | tail -4
args=""; for c in sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac; do args="$args yume_p1video:$c:$D/yume_p1video/yume_${c}_S.mp4:0"; done
[ -e $P/out/yume_p1video/yume_frodobots-u31_S.mp4 ] && args="$args yume_p1video:frodobots-u31:$P/out/yume_p1video/yume_frodobots-u31_S.mp4:0"
$P/capped.sh 24G $M/mem_yr.txt $PYF $P/turn_readout.py $P/out/verify_yume_p1video.csv $args 2>&1 | grep -v Warn | tail -1
$PYF $P/turn_table.py $P/out/verify_yume_p1video.csv $P/out/verify_yume.csv $P/out/verify_v2.csv | grep -E "yume|ours|model"
echo "== SANA-WM forward speed screen: 0.2 and 0.4, four contexts, seed 42"
SANA_STEPS="0.2 0.4" SANA_SEEDS=42 $P/capped.sh 56G $M/mem_sana_s.txt $P/sana_calib.sh 2>&1 | tail -10; cp $P/out/calib_flow_sana.csv $P/out/calib_flow_sana_screen.csv
$PYF $P/calib_summary.py - $P/out/calib_flow_ours.csv $P/out/calib_flow_sana_t0.025.csv $P/out/calib_flow_sana_screen.csv | grep -E "FORWARD|sana|ours_ms0.75_F "
echo "== SANA-WM rotation 0.6 (release)"; $P/capped.sh 56G $M/mem_sana.txt $P/calib_turn.sh sana LR 0.6 2>&1 | tail -24
$PYF $P/calib_summary.py $P/out/calib_pi3x.csv | grep -E "sana|ours"
echo QUEUE_DEC20C_DONE
