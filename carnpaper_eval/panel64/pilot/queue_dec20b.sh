#!/bin/bash
# GPU queue (trimmed after adopting paper 1's settings), one job at a time, each in its own memory-capped scope.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_dec20; mkdir -p $M; S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"
PYF=/home/ashish/miniconda3/envs/flash/bin/python
echo "== MG3 feasibility on the 5090 (3 iterations, paper-1 right setting 0.030)"; MG3_ITERS=3 PILOT_MG3_CAM=0.030 $P/capped.sh 56G $M/mem_mg3.txt $P/run_mg3.sh $P/out/mg3_feas sekai-walk-02 2>&1 | tail -6
echo "== SANA-WM forward speed: release 0.025 (8 rollouts, already generated) readout"
SANA_STEPS=0.025 $P/capped.sh 24G $M/mem_sana_r.txt $P/sana_calib.sh 2>&1 | tail -2; cp $P/out/calib_flow_sana.csv $P/out/calib_flow_sana_t0.025.csv
$PYF $P/calib_summary.py - $P/out/calib_flow_ours.csv $P/out/calib_flow_sana_t0.025.csv | grep -E "FORWARD|sana|ours_ms0.75_F "
echo "== SANA-WM forward speed screen: 0.2 and 0.4, four contexts, seed 42"
SANA_STEPS="0.2 0.4" SANA_SEEDS=42 $P/capped.sh 56G $M/mem_sana_s.txt $P/sana_calib.sh 2>&1 | tail -10; cp $P/out/calib_flow_sana.csv $P/out/calib_flow_sana_screen.csv
$PYF $P/calib_summary.py - $P/out/calib_flow_ours.csv $P/out/calib_flow_sana_t0.025.csv $P/out/calib_flow_sana_screen.csv | grep -E "FORWARD|sana|ours_ms0.75_F "
echo "== DreamX rotation 1.5 (release)"; $P/capped.sh 56G $M/mem_dx.txt $P/calib_turn.sh dreamx LR 1.5 2>&1 | tail -24
echo "== Matrix-Game 2.0 mouse 0.1 (release; measured, not matched)"; $P/capped.sh 40G $M/mem_mg2.txt $P/calib_turn.sh mg2 LR 0.1 2>&1 | tail -24
echo "== YUME four seeds: paper-1 wording, aligned captions, 33 real start frames"
YUME_SWAP=1 YUME_NO_FSDP=bf16 YUME_VOCAB=paper1 YUME_CAPTION_ALIGN=1 YUME_VIDEO_START=1 $P/capped.sh 40G $M/mem_yume.txt bash $P/run_pilot.sh yume p1video $S 2>&1 | tail -8
args=""; for c in $S; do args="$args yume_p1video:$c:$P/out/yume_p1video/yume_${c}_S.mp4:0"; done
$PYF $P/turn_readout.py $P/out/verify_yume_p1video.csv $args 2>&1 | grep -v Warn | tail -1
$PYF $P/turn_table.py $P/out/verify_yume_p1video.csv $P/out/verify_yume.csv $P/out/verify_v2.csv | grep -E "yume|ours|model"
echo "== SANA-WM rotation 0.6 (release)"; $P/capped.sh 56G $M/mem_sana.txt $P/calib_turn.sh sana LR 0.6 2>&1 | tail -24
$PYF $P/calib_summary.py $P/out/calib_pi3x.csv
echo QUEUE_DEC20B_DONE
