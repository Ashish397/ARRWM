#!/bin/bash
# SANA-WM 60-s pilot at the calibrated settings (rotation 0.4 deg/frame, translation 0.2), four contexts, then flow readout + following count.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; M=$P/out/queue_dec20; O=$P/out/sana_pilot60_r0.4_t0.2; PYF=/home/ashish/miniconda3/envs/flash/bin/python
args=""
for c in sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31; do
  SANA_ROT=0.4 SANA_TRANS=0.2 SANA_EXTRA="--offload_text_encoder --refiner_kv_max_frames 7" $P/capped.sh 56G $M/mem_sana60_$c.txt $P/run_sana.sh $O $c 2>&1 | tail -2
  [ -s $O/sana_${c}_streaming.mp4 ] && args="$args sana_r0.4_t0.2:$c:$O/sana_${c}_streaming.mp4:0"
done
$P/capped.sh 24G $M/mem_sana60r.txt $PYF $P/turn_readout.py $P/out/verify_sana60.csv $args 2>&1 | grep -v Warn | tail -1
$PYF $P/follow_count.py $P/out/verify_sana60.csv $P/out/verify_sana.csv; $PYF $P/turn_table.py $P/out/verify_sana60.csv $P/out/verify_sana.csv $P/out/verify_v2.csv | grep -E "sana|ours|model"
grep -h -o '"[a-z_]*rtf[a-z_]*": [0-9.]*\|"[a-z_]*fps[a-z_]*": [0-9.]*' $O/bench_*.json | sort | uniq -c | head -12
echo QUEUE_DEC20F_DONE
