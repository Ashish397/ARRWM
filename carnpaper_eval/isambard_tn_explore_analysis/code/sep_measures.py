#!/usr/bin/env python3
"""Pose-tolerant 3-vs-1 separation measures per chunk (Dec-08): relative L2 of spatially pooled latents (pool p x p, p in
4/8/15 latent px ~ 32/64/120 px), and the stats distance (carn_stats_loss). Per chunk median/p10/p90 and per-ride separation
chunk (first chunk above a threshold for 2 consecutive chunks) for several thresholds.  python sep_measures.py DIR"""
import os, sys
from collections import defaultdict
from pathlib import Path
import torch, torch.nn.functional as Fn
import importlib.util as _ilu
_s = _ilu.spec_from_file_location("fnp", os.environ["CARN_FN_PATH"]); _m = _ilu.module_from_spec(_s); _s.loader.exec_module(_m)
d = Path(sys.argv[1]); M = defaultdict(lambda: defaultdict(list)); R = defaultdict(lambda: defaultdict(dict))
for f in sorted(d.glob("*_k3.pt")):
    g = Path(str(f)[:-6] + "_k1.pt")
    if not g.exists(): continue
    a = torch.load(f, map_location="cpu", weights_only=False); b = torch.load(g, map_location="cpu", weights_only=False)
    pa = {int(p): i for i, p in enumerate(a["positions"])}; pb = {int(p): i for i, p in enumerate(b["positions"])}
    for p in sorted(set(pa) & set(pb)):
        x3 = a["raw"][pa[p]].float().cuda(); x1 = b["raw"][pb[p]].float().cuda()
        vals = {}
        for k in (4, 8, 15):
            q3 = Fn.avg_pool2d(x3, k); q1 = Fn.avg_pool2d(x1, k)
            vals[f"pool{k}"] = float((q3 - q1).norm() / q3.norm())
        vals["stats"] = float(_m.carn_stats_loss(x1[None], x3[None]))
        for k, v in vals.items():
            M[k][p].append(v); R[k][f.stem[:-3]][p] = v
for k in M:
    print(f"=== {k}")
    print(" chunk  p10   p50   p90")
    for p in sorted(M[k]):
        t = torch.tensor(M[k][p]); q = torch.quantile(t, torch.tensor([0.1, 0.5, 0.9]))
        if p <= 16 or p % 4 == 0:
            print(f" {p:5d} {q[0]:.3f} {q[1]:.3f} {q[2]:.3f}")
    allv = torch.tensor([v for p in M[k] for v in M[k][p]])
    for th in torch.quantile(allv, torch.tensor([0.25, 0.5, 0.75])).tolist():
        sep = []
        for ride, dd in R[k].items():
            ps = sorted(dd); hit = None
            for i, p in enumerate(ps):
                if dd[p] > th and (i + 1 == len(ps) or dd[ps[i + 1]] > th):
                    hit = p; break
            sep.append(hit)
        vals = sorted(v for v in sep if v is not None); nn = sum(1 for v in sep if v is None)
        qs = (vals[len(vals) // 4], vals[len(vals) // 2], vals[3 * len(vals) // 4]) if vals else (None,) * 3
        print(f" threshold {th:.3f}: separation chunk quartiles {qs}, never {nn}/{len(sep)}")
