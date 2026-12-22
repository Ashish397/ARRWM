#!/bin/bash
# Paper-1 captions for the models that had one there (Matrix-Game 3.0, ABot, minWM): 60-s pilots on the four contexts, vs the neutral sentence.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_dec20; PYF=/home/ashish/miniconda3/envs/flash/bin/python
S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"
ROBOT="a first-person view from a small delivery robot on a sidewalk in a residential street, houses and parked cars, daytime, clear weather."
MWCAP="A first-person view from a small delivery robot driving on a sidewalk street in a residential area, houses and parked cars, daytime."
mg3() { MG3_ITERS=26 PILOT_MG3_CAM_L=0.040 PILOT_MG3_CAM_R=0.030 PILOT_MG3_T5CPU=1 MG3_VAE=mg_lightvae_v2 $P/capped.sh 56G $M/mem_mg3h.txt $P/run_mg3.sh "$@" 2>&1 | grep -E "PILOT|DONE" | cut -c1-260; }
echo "== MG3 paper-1 caption"; a=""
for c in $S; do MG3_PROMPT_TEXT="$ROBOT" mg3 $P/out/mg3_p1cap $c; a="$a mg3_p1cap:$c:$P/out/mg3_p1cap/mg3_${c}_S.mp4:1"; done
echo "== MG3 neutral caption, 5090 config (sekai-walk-02 exists)"
for c in $S; do [ -s $P/out/mg3_5090_60s/mg3_${c}_S.mp4 ] || mg3 $P/out/mg3_5090_60s $c; a="$a mg3_neutral5090:$c:$P/out/mg3_5090_60s/mg3_${c}_S.mp4:1"; done
$P/capped.sh 24G $M/mem_h1.txt $PYF $P/turn_readout.py $P/out/verify_mg3_caps.csv $a 2>&1 | grep -v Warn | tail -1
$PYF $P/follow_count.py $P/out/verify_mg3_caps.csv $P/out/verify_isambard60.csv | grep mg3
echo "== ABot paper-1 caption"; a=""
for c in $S; do ABOT_PROMPT_TEXT="| unknown | $ROBOT" ABOT_VAE=taew2_2 ABOT_SECONDS=60 $P/capped.sh 56G $M/mem_aboth.txt $P/run_abot.sh $P/out/abot_p1cap $c 2>&1 | tail -1 | cut -c1-200; a="$a abot_p1cap:$c:$P/out/abot_p1cap/abot_${c}_S.mp4:1"; done
$P/capped.sh 24G $M/mem_h2.txt $PYF $P/turn_readout.py $P/out/verify_abot_p1cap.csv $a 2>&1 | grep -v Warn | tail -1
$PYF $P/follow_count.py $P/out/verify_abot_p1cap.csv $P/out/verify_abot.csv | grep abot
echo "== minWM paper-1 caption"; a=""
PILOT_CAP="$MWCAP" $P/capped.sh 56G $M/mem_mwh.txt bash $P/run_pilot.sh minwm p1cap $S 2>&1 | tail -4 | cut -c1-200
for c in $S; do a="$a minwm_p1cap:$c:$P/out/minwm_p1cap/minwm_aligned32_${c}_S.mp4:29 minwm_neutral:$c:$P/out/minwm_base/minwm_aligned32_${c}_S.mp4:29"; done
$P/capped.sh 24G $M/mem_h3.txt $PYF $P/turn_readout.py $P/out/verify_minwm_caps.csv $a 2>&1 | grep -v Warn | tail -1
$PYF $P/follow_count.py $P/out/verify_minwm_caps.csv | grep minwm
echo QUEUE_DEC20H_DONE
