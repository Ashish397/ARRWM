#!/bin/bash
# Ours: calibration rollouts, then both readouts (Pi3X yaw, paper-1 scripts; CoTracker-PCA flow).
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; O=$P/out/calib_ours; S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"
$P/calib_ours.sh
a=""; b=""
for job in F:0 L:0 R:0 FL:0 FR:0 F:1; do d=${job%%:*}; sd=${job##*:}; for c in $S; do v=$O/${d}_s$sd/ours_${c}_${d}.mp4; [ -s $v ] || continue
  a="$a ours_ms0.75_s$sd:$c:$d:$v:36"; b="$b ours_ms0.75_${d}_s$sd:$c:$v:36"; done; done
/home/ashish/miniconda3/envs/sana_wm_eval/bin/python $P/pi3x_readout.py $P/out/calib_pi3x.csv 6 $a 2>&1 | grep -v -i warn | tail -26
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_readout.py $P/out/calib_flow_ours.csv $b 2>&1 | grep -v Warn | tail -1
echo CALIB_OURS_ALL_DONE
