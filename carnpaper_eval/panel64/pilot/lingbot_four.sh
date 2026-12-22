#!/bin/bash
# LingBot 60-s pilot on the four seeds at per-side turn steps from the Action Forcing calibration, then the turn readout.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; tag=$1; O=$P/out/lingbot_$tag; S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"; args=""
while [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 5; done     # one GPU job at a time: wait for the given pid
bash $P/run_pilot.sh lingbot $tag $S
for c in $S; do args="$args lingbot_L${PILOT_LB_STEPR_L}_R${PILOT_LB_STEPR_R}:$c:$O/lingbot_${c}_S.mp4:0"; done
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_readout.py $P/out/verify_lb_$tag.csv $args 2>&1 | grep -v Warn | tail -1
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_table.py $P/out/verify_lb_$tag.csv $P/out/verify_v1.csv $P/out/verify_v2.csv | grep -E "lingbot|ours_steer0.75|model"
/home/ashish/miniconda3/envs/flash/bin/python - <<PY
import pandas as pd, numpy as np
d = pd.read_csv("$P/out/verify_lb_$tag.csv")
for ctx, g in d.groupby("context"):
    g = g.sort_values("t_s"); seg = (g.t_s // 6).astype(int)
    print(" ", ctx[:18].ljust(18), "  ".join(f"{gg.cmd.iloc[-1]}:{np.median(gg.steer_px_per_s.values[1:]):+.0f}" for s, gg in g.groupby(seg)))
PY
echo LINGBOT_FOUR_DONE
