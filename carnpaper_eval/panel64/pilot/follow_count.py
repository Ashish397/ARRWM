"""Command following over turn segments of the 60-s pilot (definition of 2026-12-19): per 6-s turn segment, median steer
(units/s) over its chunks excluding the first chunk after the switch; right way = sign matches and |median| >= 150, no turn = |median| < 150.
Usage: follow_count.py <readout csv> [...]"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __import__("os").path.dirname(__file__)); import sched
d = pd.concat([pd.read_csv(f) for f in sys.argv[1:]])
for m, gm in d.groupby("model", sort=False):
    r = w = n = 0; mags = []; nctx = gm.context.nunique()
    for c, g in gm.groupby("context"):
        g = g.sort_values("t_s"); seg = (g.t_s // 6).astype(int)
        for s, gg in g.groupby(seg):
            cmd = sched.schedule(c)[s] if s < len(sched.schedule(c)) else None
            if cmd not in sched.YAW or len(gg) < 3: continue
            med = float(np.median(gg.steer_px_per_s.values[1:]))
            if abs(med) < 150: n += 1
            elif np.sign(med) == sched.YAW[cmd]: r += 1; mags.append(abs(med))
            else: w += 1
    print(f"{m:24s} contexts {nctx}  turn segments {r + w + n}: right way {r} / wrong way {w} / no turn {n}   median |steer| right-way {np.median(mags) if mags else float('nan'):.0f}")
