#!/bin/bash
# SANA-WM forward-speed calibration (rule fixed in memory before results): constant forward command for 6 s from the seed,
# four contexts x two sampling seeds = 8 rollouts per translation-speed step; flow throttle readout; release step 0.025 included.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"; args=""
while [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 5; done
for t in ${SANA_STEPS:-0.025 0.05 0.1 0.2}; do for sd in ${SANA_SEEDS:-42 43}; do O=$P/out/calib_sana/t${t}_s$sd
  for c in $S; do
    [ -s $O/sana_${c}_streaming.mp4 ] || SANA_SECONDS=6 SANA_ACTION=w-96 SANA_TRANS=$t SANA_SEED=$sd SANA_EXTRA="--offload_text_encoder --refiner_kv_max_frames 7" $P/run_sana.sh $O $c | tail -1
    args="$args sana_t${t}_s$sd:$c:$O/sana_${c}_streaming.mp4:0"
  done; done; done
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_readout.py $P/out/calib_flow_sana.csv $args 2>&1 | grep -v Warn | tail -1
echo SANA_CALIB_DONE
