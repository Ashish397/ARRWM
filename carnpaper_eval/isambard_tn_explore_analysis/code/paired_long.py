#!/usr/bin/env python3
"""Paired (same context, same noise) difference of TN statistics between two gen_long runs, per time bin,
with a context bootstrap 95% CI.  python paired_long.py long/<A> long/<B>   (reports B - A)"""
import glob, sys
from pathlib import Path
import numpy as np, torch
A, B = Path(sys.argv[1]), Path(sys.argv[2])
RAW = len(sys.argv) > 3 and sys.argv[3] == "raw"   # model's own prediction, before commit corrections
def load(D):
    out = {}
    for f in glob.glob(str(D / "*_long.pt")):
        r = torch.load(f, weights_only=False); rs = r["real_std"].clamp_min(1e-6)
        mu, sd, tv = (r["raw_pred_mean"], r["raw_pred_std"], r["raw_pred_tv"]) if RAW else (r["mean"], r["std"], r["tv"])
        out[r["context_id"]] = (((mu - r["real_mean"]).norm(dim=1) / rs.norm()).numpy(),
                                (sd / rs).mean(dim=1).numpy(), (tv / r["real_tv"]).numpy(),
                                (np.array(r["positions"]) - 2) * r["chunk_seconds"])
    return out
a, b = load(A), load(B); ids = sorted(set(a) & set(b)); secs = a[ids[0]][3]
rng = np.random.default_rng(0)
print(f"{'RAW ' if RAW else ''}{B.name} minus {A.name}, {len(ids)} paired contexts; |x-1| for contrast/texture (distance from real)")
for lo, hi in [(0, 6), (6, 12), (12, 18), (18, 30), (30, 45), (45, 60)]:
    m = (secs > lo) & (secs <= hi)
    if not m.any(): continue
    cells = []
    for k, f in [(0, lambda x: x), (1, lambda x: np.abs(x - 1)), (2, lambda x: np.abs(x - 1))]:
        d = np.array([f(b[i][k][m]).mean() - f(a[i][k][m]).mean() for i in ids])
        bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        lo_, hi_ = np.percentile(bs, [2.5, 97.5]); cells.append(f"{d.mean():+.3f} [{lo_:+.3f},{hi_:+.3f}]")
    print(f"{lo:2d}-{hi:2d} s  drift {cells[0]}   |contrast-1| {cells[1]}   |texture-1| {cells[2]}")
