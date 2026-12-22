#!/bin/bash
# minWM with paper 1's production motion settings (MW_STEPT 0.32 / MW_STEPR 3.0 per latent, 13 real frames -> 4 seed latents) but the NEUTRAL sentence:
# with paper 1's delivery-robot caption it draws a third-person robot/vehicle on every non-robot context viewed (out/minwm_p1prod). 4 pilot contexts, 60 s.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_dec20; PYF=/home/ashish/miniconda3/envs/flash/bin/python
S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"
while kill -0 $WAIT_PID 2>/dev/null; do sleep 10; done
export MW_STEPT=0.32 MW_STEPR=3.0 PILOT_MW_SEED_LAT=4 PILOT_MW_SEED_START=20 PILOT_MW_NUMLAT=244
$P/capped.sh 56G $M/mem_mwl.txt bash $P/run_pilot.sh minwm p1step_neutral $S 2>&1 | tail -4 | cut -c1-200
a=""; for c in $S; do a="$a minwm_p1step_neutral:$c:$P/out/minwm_p1step_neutral/minwm_aligned32_${c}_S.mp4:13"; done
$P/capped.sh 24G $M/mem_l1.txt $PYF $P/turn_readout.py $P/out/verify_minwm_p1step_neutral.csv $a 2>&1 | grep -v Warn | tail -1
$PYF $P/follow_count.py $P/out/verify_minwm_p1step_neutral.csv $P/out/verify_minwm_p1prod.csv $P/out/verify_minwm_caps.csv | grep minwm
$PYF $P/ab_cmd_table.py $P/out/verify_minwm_p1step_neutral.csv $P/out/verify_minwm_p1prod.csv
echo QUEUE_DEC20L_DONE
