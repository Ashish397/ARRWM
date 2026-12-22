#!/bin/bash
# SANA-WM 60-s pilot on four seeds (fp4/fp4). The refiner attention window is the largest of 7, 5, 3 that survives a full 60 s on the first seed;
# the same window is then used for all seeds. Then the turn readout.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"; K=""
ok() { tr '\r' '\n' < $1 | grep -q "\[streaming\] done"; }
for k in 7 5 3; do
  O=$P/out/sana_base_kv$k
  SANA_EXTRA="--offload_text_encoder --refiner_kv_max_frames $k" SANA_SECONDS=60 $P/run_sana.sh $O sekai-walk-02
  if ok $O/log_sekai-walk-02.txt; then K=$k; break; else tr '\r' '\n' < $O/log_sekai-walk-02.txt | grep -o "this process has [0-9.]* GiB" | head -1; echo "KV60_FAIL $k"; fi
done
[ -z "$K" ] && { echo "SANA_FOUR no window fits"; exit 0; }
echo "KV60_FIT $K"; O=$P/out/sana_base_kv$K; args=""
for c in $S; do
  [ $c = sekai-walk-02 ] || SANA_EXTRA="--offload_text_encoder --refiner_kv_max_frames $K" SANA_SECONDS=60 $P/run_sana.sh $O $c
  tr '\r' '\n' < $O/log_$c.txt | grep "\[streaming\] done" | grep -o "frames=.*peak_mem=[0-9.]*GB"; tr '\r' '\n' < $O/log_$c.txt | grep -o "steady_realtime=[0-9.]*" | tail -1
  [ -s $O/sana_${c}_streaming.mp4 ] && args="$args sana_kv$K:$c:$O/sana_${c}_streaming.mp4:0"
done
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_readout.py $P/out/verify_sana.csv $args 2>&1 | grep -v Warn | tail -1
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_table.py $P/out/verify_sana.csv $P/out/verify_v2.csv 2>/dev/null | grep -E "sana|ours|model"
/home/ashish/miniconda3/envs/flash/bin/python - <<PY 2>/dev/null
import pandas as pd, numpy as np
d = pd.read_csv("$P/out/verify_sana.csv")
for ctx, g in d.groupby("context"):
    g = g.sort_values("t_s"); seg = (g.t_s // 6).astype(int)
    print(" ", ctx[:18].ljust(18), "  ".join(f"{gg.cmd.iloc[-1]}:{np.median(gg.steer_px_per_s.values[1:]):+.0f}" for s, gg in g.groupby(seg) if len(gg) > 2))
PY
for c in $S; do nice ffmpeg -v error -y -i $O/sana_${c}_streaming.mp4 -vf "fps=1/5,scale=320:-1,tile=6x2" -frames:v 1 $O/sheet_$c.jpg; done
echo SANA_FOUR_DONE
