"""Paired per-command summary of flow readouts: for each model, median |steer| and median throttle (units/s) over chunks of each command type
(first chunk after each switch excluded), by half of the rollout (0-30 s, 30-60 s). Usage: ab_cmd_table.py <readout csv> [...]"""
import sys, numpy as np, pandas as pd
d = pd.concat([pd.read_csv(f) for f in sys.argv[1:]])
d["seg"] = (d.t_s // 6).astype(int); d["half"] = np.where(d.t_s < 30, "0-30s", "30-60s")
d = d.sort_values(["model", "context", "t_s"]); d = d[d.groupby(["model", "context", "seg"]).cumcount() > 0]
for m, gm in d.groupby("model", sort=False):
    print(m, "contexts", gm.context.nunique())
    for cmd in ["N", "F", "L", "R", "FL", "FR"]:
        g = gm[gm.cmd == cmd]
        if len(g) == 0: continue
        row = [f"  {cmd:2s} chunks {len(g):3d}"]
        for h in ["0-30s", "30-60s"]:
            gh = g[g.half == h]
            row.append(f"{h}: steer {np.median(gh.steer_px_per_s) if len(gh) else float('nan'):+7.0f} throttle {np.median(gh.thr_px_per_s) if len(gh) else float('nan'):+7.0f} (n {len(gh)})")
        print("   ".join(row))
