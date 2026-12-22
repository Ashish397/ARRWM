#!/bin/bash
# minWM in paper 1's production setup (sbatch/minwm_full.sbatch): MW_STEPT 0.32 / MW_STEPR 3.0 per latent, 13 real frames -> 4 seed latents,
# runner-default delivery-robot caption. 60-s pilot schedule on the 4 pilot contexts, then the flow readout and following count.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_dec20; PYF=/home/ashish/miniconda3/envs/flash/bin/python
S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"
MWCAP="A first-person view from a small delivery robot driving on a sidewalk street in a residential area, houses and parked cars, daytime."
while kill -0 $WAIT_PID 2>/dev/null; do sleep 10; done
export MW_STEPT=0.32 MW_STEPR=3.0 PILOT_MW_SEED_LAT=4 PILOT_MW_SEED_START=20 PILOT_MW_NUMLAT=244
PILOT_CAP="$MWCAP" $P/capped.sh 56G $M/mem_mwj.txt bash $P/run_pilot.sh minwm p1prod $S 2>&1 | tail -4 | cut -c1-200
a=""; for c in $S; do a="$a minwm_p1prod:$c:$P/out/minwm_p1prod/minwm_aligned32_${c}_S.mp4:13"; done
$P/capped.sh 24G $M/mem_j1.txt $PYF $P/turn_readout.py $P/out/verify_minwm_p1prod.csv $a 2>&1 | grep -v Warn | tail -1
$PYF $P/follow_count.py $P/out/verify_minwm_p1prod.csv $P/out/verify_minwm_caps.csv | grep minwm
$PYF $P/turn_table.py $P/out/verify_minwm_p1prod.csv $P/out/verify_minwm_caps.csv 2>/dev/null | grep -E "minwm|model"
grep -h "seed frames\|step_t\|seed_start" $P/out/minwm_p1prod/log_sekai-walk-02.txt | head -3 | cut -c1-240
echo QUEUE_DEC20J_DONE
