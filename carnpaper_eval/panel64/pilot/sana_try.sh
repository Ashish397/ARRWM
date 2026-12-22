#!/bin/bash
# SANA-WM 9-s memory probes on one seed, one after the other: A) no torch.compile, B) refiner attention window 2 (vendor's documented lower-memory setting).
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot
for t in "nocompile:--offload_text_encoder --no_compile" "kv2:--offload_text_encoder --refiner_kv_max_frames 2"; do
  tag=${t%%:*}; SANA_EXTRA="${t#*:}" SANA_SECONDS=9 $P/run_sana.sh $P/out/sana_try_$tag sekai-walk-02
  L=$P/out/sana_try_$tag/log_sekai-walk-02.txt
  tr '\r' '\n' < $L | grep -E "OutOfMemory|realtime|fps|peak|\[stream\]|refiner-nvfp4|nvfp4\]" | tail -6 | cut -c1-300
  head -c 900 $P/out/sana_try_$tag/bench_sekai-walk-02.json 2>/dev/null; echo; echo "== $tag done"
done
