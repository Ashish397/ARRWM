#!/usr/bin/env python3
"""Paired summary of luma_flicker.py outputs.  python luma_summary.py DIR TAG_A TAG_B   (files DIR/TAG__g*.pt)
Per window: A and B medians of (gen - real) mean luma [0-255], gen/real luma std, gen/real flicker1 and flicker2;
paired A-B difference with a context bootstrap 95% CI.  Chunk c covers seconds [(c)*12/16, (c+1)*12/16) after the seed."""
import glob, sys
import numpy as np, torch
d, A, B = sys.argv[1:4]
def load(tag):
    r = {}
    for f in sorted(glob.glob(f"{d}/{tag}__g*.pt")):
        r.update(torch.load(f, weights_only=False))
    return r
ra, rb = load(A), load(B)
ctx = sorted(set(ra) & set(rb))
print(f"{A} vs {B}: {len(ctx)} paired contexts")
SEC = 12 / 16          # 3 latent frames -> 12 video frames at 16 fps
wins = [(0, 6), (6, 12), (12, 18), (18, 30), (30, 45), (45, 60)]
rng = np.random.default_rng(0)
def metric(rec, key, lo, hi):
    g = rec["gen"][key].numpy(); t = np.arange(len(g)) * SEC
    m = (t >= lo) & (t < hi)
    if not m.any(): return np.nan
    v = g[m].mean()
    return v - rec["real"][key] if key == "mean" else v / max(rec["real"][key], 1e-6)
for key, lab in [("mean", "brightness gen-real (0-255)"), ("std", "contrast gen/real"), ("fl1", "flicker |dY| gen/real"),
                 ("fl2", "jitter |d2Y| gen/real")]:
    print(f"\n{lab}")
    for lo, hi in wins:
        a = np.array([metric(ra[c], key, lo, hi) for c in ctx]); b = np.array([metric(rb[c], key, lo, hi) for c in ctx])
        ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]; dlt = a - b
        bs = [rng.choice(dlt, len(dlt)).mean() for _ in range(2000)]
        print(f"  {lo:2d}-{hi:2d} s  {A} {np.median(a):+7.3f}  {B} {np.median(b):+7.3f}   A-B mean {dlt.mean():+.3f} "
              f"[{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]  n={len(dlt)}")
