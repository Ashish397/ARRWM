#!/bin/bash
# YUME 60-s pilot on the remaining three seeds (low-memory path), then the four-seed turn readout.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; O=$P/out/yume_base; args=""
YUME_SWAP=1 YUME_NO_FSDP=bf16 bash $P/run_pilot.sh yume base spatialvid-sample13 ego4d-fe3d59ac frodobots-u31
for c in sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31; do args="$args yume_turn4:$c:$O/yume_${c}_S.mp4:0"; done
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_readout.py $P/out/verify_yume.csv $args 2>&1 | grep -v Warn | tail -1
/home/ashish/miniconda3/envs/flash/bin/python $P/turn_table.py $P/out/verify_yume.csv $P/out/verify_abot.csv $P/out/verify_mg2.csv $P/out/verify_v2.csv | grep -E "yume|abot|mg2|ours|model"
/home/ashish/miniconda3/envs/flash/bin/python - <<PY
import pandas as pd, numpy as np
d = pd.read_csv("$P/out/verify_yume.csv")
for ctx, g in d.groupby("context"):
    g = g.sort_values("t_s"); seg = (g.t_s // 6).astype(int)
    print(" ", ctx[:18].ljust(18), "  ".join(f"{gg.cmd.iloc[-1]}:{np.median(gg.steer_px_per_s.values[1:]):+.0f}" for s, gg in g.groupby(seg)))
PY
echo YUME_FOUR_DONE
