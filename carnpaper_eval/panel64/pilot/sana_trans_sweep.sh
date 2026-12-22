#!/bin/bash
# SANA-WM forward-speed response curve: one seed, 60 s, pilot schedule, translation speed 0.05 / 0.1 / 0.15 (vendor default 0.025 already run).
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; c=sekai-walk-02; args="sana_t0.025:$c:$P/out/sana_base_kv7/sana_${c}_streaming.mp4:0"
for t in 0.05 0.1 0.15; do
  O=$P/out/sana_t$t; SANA_TRANS=$t SANA_EXTRA="--offload_text_encoder --refiner_kv_max_frames 7" SANA_SECONDS=60 $P/run_sana.sh $O $c
  [ -s $O/sana_${c}_streaming.mp4 ] && args="$args sana_t$t:$c:$O/sana_${c}_streaming.mp4:0"
  nice ffmpeg -v error -y -i $O/sana_${c}_streaming.mp4 -vf "fps=1/5,scale=320:-1,tile=6x2" -frames:v 1 $O/sheet_$c.jpg
done
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_readout.py $P/out/tune_sana_trans.csv $args 2>&1 | grep -v Warn | tail -1
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_table.py $P/out/tune_sana_trans.csv $P/out/verify_v2.csv 2>/dev/null | grep -E "sana|ours|model"
echo SANA_SWEEP_DONE
