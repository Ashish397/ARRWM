#!/usr/bin/env python3
"""Aligned (zoom + shift) residual per chunk on the 3-vs-1 rollouts (G3W, shared noise): median/p10/p90 per chunk, and
the fraction of pairs above candidate rejection thresholds, for chunks before vs after each ride's coarse minimum.
  python align_calib.py DIR"""
import sys, torch
from pathlib import Path
sys.path.insert(0, "/scratch/u6ye/as1748.u6ye/ARRWM")
from model.carn_align import estimate_align
d = Path(sys.argv[1]); per = {}; ride = []
for f in sorted(d.glob("*_k3.pt")):
    a = torch.load(f, map_location="cpu", weights_only=False); b = torch.load(str(f)[:-6] + "_k1.pt", map_location="cpu", weights_only=False)
    pa = {int(p): i for i, p in enumerate(a["positions"])}; pb = {int(p): i for i, p in enumerate(b["positions"])}
    cs = sorted(set(pa) & set(pb))
    x1 = torch.stack([a["raw"][pa[c]] for c in cs]).float().cuda(); x2 = torch.stack([b["raw"][pb[c]] for c in cs]).float().cuda()
    s, tx, ty, r = estimate_align(x1, x2)
    raw = ((x1 - x2).flatten(1).norm(dim=1) / x2.flatten(1).norm(dim=1)).cpu()
    for c, rr, rw, ss in zip(cs, r.cpu().tolist(), raw.tolist(), s.cpu().tolist()):
        per.setdefault(c, []).append((rr, rw, ss))
    ride.append((cs, r.cpu()))
print(" chunk  aligned p10/p50/p90 | raw p50 | zoom!=1 frac")
for c in sorted(per):
    t = torch.tensor([x[0] for x in per[c]]); q = torch.quantile(t, torch.tensor([0.1, 0.5, 0.9]))
    if c <= 16 or c % 4 == 0:
        print(f" {c:5d}  {q[0]:.3f} {q[1]:.3f} {q[2]:.3f} | {torch.tensor([x[1] for x in per[c]]).median():.3f} | "
              f"{sum(1 for x in per[c] if abs(x[2] - 1) > 1e-6) / len(per[c]):.2f}", flush=True)
allr = torch.tensor([x[0] for c in per for x in per[c] if c <= 12])
for th in (0.3, 0.4, 0.5, 0.6, 0.7):
    late = torch.tensor([x[0] for c in per for x in per[c] if c >= 30])
    print(f" threshold {th}: rejected {100 * (allr > th).float().mean():.0f}% of chunk 3-12 pairs, {100 * (late > th).float().mean():.0f}% of chunk 30-40 pairs", flush=True)
