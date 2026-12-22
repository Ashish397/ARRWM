#!/bin/bash
# SANA-WM: largest refiner attention window (vendor default 11) that fits the 5090 in fp4/fp4. 9-s probes, descending, stop at the first that runs.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot
for k in 9 7 5 3; do
  SANA_EXTRA="--offload_text_encoder --refiner_kv_max_frames $k" SANA_SECONDS=9 $P/run_sana.sh $P/out/sana_kv$k sekai-walk-02
  L=$P/out/sana_kv$k/log_sekai-walk-02.txt
  if tr '\r' '\n' < $L | grep -q "\[streaming\] done"; then tr '\r' '\n' < $L | grep "\[streaming\] done" | grep -o "frames=.*peak_mem=[0-9.]*GB"; tr '\r' '\n' < $L | grep -o "steady_realtime=[0-9.]*"; echo "KV_FIT $k"; break
  else tr '\r' '\n' < $L | grep -o "OutOfMemoryError.\{0,60\}\|this process has [0-9.]* GiB" | head -2; echo "KV_OOM $k"; fi
done
