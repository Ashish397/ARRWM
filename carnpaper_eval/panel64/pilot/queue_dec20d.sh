#!/bin/bash
# After queue_dec20c: DreamX 60-s readout (Isambard videos), then complete SANA-WM translation 0.2 to 8 rollouts (seed 43) and apply the rule.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_dec20; D=$P/out/isambard_calib; PYF=/home/ashish/miniconda3/envs/flash/bin/python
while [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 5; done
a=""; for c in sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31; do a="$a dreamx_L1.0_R0.9:$c:$D/dreamx_pilot60_rL1.0R0.9/${c}_S_seeds_seed65_${c}_f0.mp4:1"; done
$P/capped.sh 24G $M/mem_dxr.txt $PYF $P/turn_readout.py $P/out/verify_dreamx60.csv $a 2>&1 | grep -v Warn | tail -1
$PYF $P/follow_count.py $P/out/verify_dreamx60.csv; $PYF $P/turn_table.py $P/out/verify_dreamx60.csv $P/out/verify_v2.csv | grep -E "dreamx_L|ours|model"
echo "== SANA-WM translation 0.2: seeds 42+43 = 8 rollouts"
SANA_STEPS=0.2 $P/capped.sh 56G $M/mem_sana_02.txt $P/sana_calib.sh 2>&1 | tail -6; cp $P/out/calib_flow_sana.csv $P/out/calib_flow_sana_t0.2.csv
$PYF $P/calib_summary.py - $P/out/calib_flow_ours.csv $P/out/calib_flow_sana_t0.025.csv $P/out/calib_flow_sana_t0.2.csv | grep -E "FORWARD|sana|ours_ms0.75_F "
echo QUEUE_DEC20D_DONE
