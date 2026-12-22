#!/bin/bash
# ABot-World 60-s pilot on the four seeds (vendor streaming decoder taew2_2), then the turn readout.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; O=$P/out/abot_base; S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"; args=""
for c in $S; do ABOT_VAE=taew2_2 ABOT_SECONDS=60 $P/run_abot.sh $O $c; grep -E "abot-pilot\] DONE|Error" $O/log_$c.txt | tail -1 | cut -c1-330; args="$args abot:$c:$O/abot_${c}_S.mp4:1"; done
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_readout.py $P/out/verify_abot.csv $args 2>&1 | grep -v Warn | tail -1
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_table.py $P/out/verify_abot.csv $P/out/verify_mg2.csv $P/out/verify_v2.csv | grep -E "abot|mg2|ours|model"
/home/ashish/miniconda3/envs/flash/bin/python - <<PY
import pandas as pd, numpy as np
d = pd.read_csv("$P/out/verify_abot.csv")
for ctx, g in d.groupby("context"):
    g = g.sort_values("t_s"); seg = (g.t_s // 6).astype(int)
    print(" ", ctx[:18].ljust(18), "  ".join(f"{gg.cmd.iloc[-1]}:{np.median(gg.steer_px_per_s.values[1:]):+.0f}" for s, gg in g.groupby(seg)))
PY
echo ABOT_FOUR_DONE
