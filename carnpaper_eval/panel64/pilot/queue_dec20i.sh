#!/bin/bash
# Matrix-Game 3.0, 5090 configuration (T5 on CPU, light VAE): 6-s held-turn check at L 0.040 / R 0.030 with paper 1's caption, then with the neutral caption.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_dec20; S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"
ROBOT="a first-person view from a small delivery robot on a sidewalk in a residential street, houses and parked cars, daytime, clear weather."
NEUT="A first-person view of an outdoor environment."
for cap in p1cap neutral; do [ $cap = p1cap ] && T="$ROBOT" || T="$NEUT"; args=""
  for d in L FL R FR; do O=$P/out/mg3_calib5090_${cap}_$d; case $d in L|FL) nm=mg3${cap}_L0.040;; *) nm=mg3${cap}_R0.030;; esac
    for c in $S; do [ -s $O/mg3_${c}_S.mp4 ] || MG3_PROMPT_TEXT="$T" PILOT_CONST_CMD=$d MG3_ITERS=3 PILOT_MG3_CAM_L=0.040 PILOT_MG3_CAM_R=0.030 PILOT_MG3_T5CPU=1 MG3_VAE=mg_lightvae_v2 \
        $P/capped.sh 56G $M/mem_mg3i.txt $P/run_mg3.sh $O $c 2>&1 | grep PILOT | cut -c1-120
      [ -s $O/mg3_${c}_S.mp4 ] && args="$args $nm:$c:$d:$O/mg3_${c}_S.mp4:1" || echo "MISSING $O $c"; done; done
  $P/capped.sh 24G $M/mem_i_$cap.txt /home/ashish/miniconda3/envs/sana_wm_eval/bin/python $P/pi3x_readout.py $P/out/calib_pi3x_mg3caps.csv 6 $args 2>&1 | grep -v -i warn | tail -1
  /home/ashish/miniconda3/envs/flash/bin/python $P/calib_summary.py $P/out/calib_pi3x_mg3caps.csv | grep mg3 | cut -c1-330
  echo "CAP_DONE $cap"
done
echo QUEUE_DEC20I_DONE
