"""Calibration summary under the rule fixed before results (memory eval-panel64-plan, 2026-12-20):
turns   - Pi3X |total yaw| over a 6-s constant-command rollout; per side 8 rollouts (4 contexts x pure turn + forward diagonal);
          target T = ours' median; band 25-50 deg / >= 6 of 8 in 12.5-100 / closest to 37 if T is inside 25-50, else the same proportions around T.
forward - CoTracker-PCA throttle (units/s at 832x480), mean over the rollout; 8 pure-forward rollouts (4 contexts x 2 sampling seeds);
          target V = ours' median; matched if median in 0.68V-1.35V and >= 6 of 8 in 0.34V-2.7V; pick = measured step closest to V.
Usage: calib_summary.py <pi3x csv or -> <flow csv> [<flow csv> ...]      model names: <name>_s<seed> (flow), any (pi3x)"""
import sys, re
import numpy as np, pandas as pd
pi, flows = sys.argv[1], sys.argv[2:]
if pi != "-":
    d = pd.read_csv(pi); d["m"] = d.model.str.replace(r"_s\d+$", "", regex=True)
    ours = d[d.m.str.startswith("ours")]
    tgt = {}
    for side, dirs in (("left", ("L", "FL")), ("right", ("R", "FR"))):
        g = ours[ours.dir.isin(dirs) & (ours.status == "ok")]
        if len(g): tgt[side] = float(np.median(np.abs(g.yaw)))
    print("TURNS (Pi3X deg per 6-s rollout, + = right)")
    for m, gm in d.groupby("m", sort=False):
        for side, dirs, sgn in (("left", ("L", "FL"), -1), ("right", ("R", "FR"), 1)):
            g = gm[gm.dir.isin(dirs)]
            if not len(g): continue
            ok = g[g.status == "ok"]; a = np.abs(ok.yaw.values); T = tgt.get(side, float("nan"))
            lo, hi, wlo, whi, aim = (25, 50, 12.5, 100, 37.0) if 25 <= T <= 50 else (0.68 * T, 1.35 * T, 0.34 * T, 2.7 * T, T)
            med = float(np.median(a)) if len(a) else float("nan"); inw = int(((a >= wlo) & (a <= whi)).sum()); wrong = int((np.sign(ok.yaw.values) != sgn).sum())
            print(f"  {m:28s} {side:5s} median |yaw| {med:6.1f}  (target {T:5.1f}, band {lo:.1f}-{hi:.1f})  in wide band {inw}/{len(g)}  wrong sign {wrong}  not ok {len(g) - len(ok)}"
                  f"  {'MATCHED' if lo <= med <= hi and inw >= 6 else 'not matched'}  |median-aim| {abs(med - aim):.1f}   per rollout " + " ".join(f"{r.dir}:{r.yaw:+.0f}" if r.status == "ok" else f"{r.dir}:{r.status}" for r in g.itertuples()))
        g = gm[(gm.dir == "F") & (gm.status == "ok")]
        if len(g): print(f"  {m:28s} F     median yaw {np.median(g.yaw):+.1f}  fwd (median depths) {np.median(g.fwd):+.3f}  n {len(g)}")
if flows:
    f = pd.concat([pd.read_csv(x) for x in flows]); f["m"] = f.model.str.replace(r"_s\d+$", "", regex=True)
    r = f.groupby(["m", "model", "context"], sort=False).thr_px_per_s.mean().reset_index()       # one number per rollout: mean throttle over the 6 s
    o = r[r.m.str.startswith("ours") & r.m.str.contains("_F")]
    V = float(np.median(o.thr_px_per_s)) if len(o) else float("nan")
    print(f"FORWARD (flow throttle, units/s; target V = ours' median = {V:.0f}; band {0.68 * V:.0f}-{1.35 * V:.0f}, wide {0.34 * V:.0f}-{2.7 * V:.0f})")
    for m, g in r.groupby("m", sort=False):
        if m.startswith("ours") and "_F" not in m: continue
        a = g.thr_px_per_s.values; med = float(np.median(a)); inw = int(((a >= 0.34 * V) & (a <= 2.7 * V)).sum())
        print(f"  {m:28s} median {med:7.0f}  in wide band {inw}/{len(a)}  {'MATCHED' if 0.68 * V <= med <= 1.35 * V and inw >= 6 else 'not matched'}  |median-V| {abs(med - V):.0f}   per rollout " + " ".join(f"{x:.0f}" for x in a))
