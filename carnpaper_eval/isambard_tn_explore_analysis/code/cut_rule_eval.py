#!/usr/bin/env python3
"""Per-ride cut chunk under 'minimum with patience P' (cut at the running minimum once the next P chunks are all higher),
on the 3-vs-1 rollouts (G3W, shared noise). Measures: raw relL2 (the gate's), coarse (15x15-pooled) relL2; each raw or
smoothed with a causal mean over the last k chunks. Prints quartiles of the cut chunk.   python cut_rule_eval.py DIR"""
import sys
from pathlib import Path
import torch, torch.nn.functional as Fn
d = Path(sys.argv[1]); series = {"raw": [], "coarse": []}
for f in sorted(d.glob("*_k3.pt")):
    g = Path(str(f)[:-6] + "_k1.pt")
    a = torch.load(f, map_location="cpu", weights_only=False); b = torch.load(g, map_location="cpu", weights_only=False)
    pa = {int(p): i for i, p in enumerate(a["positions"])}; pb = {int(p): i for i, p in enumerate(b["positions"])}
    cs = sorted(set(pa) & set(pb)); r, c = [], []
    for p in cs:
        x3 = a["raw"][pa[p]].float(); x1 = b["raw"][pb[p]].float()
        r.append(float((x3 - x1).norm() / x3.norm()))
        q3 = Fn.avg_pool2d(x3, 15); q1 = Fn.avg_pool2d(x1, 15); c.append(float((q3 - q1).norm() / q3.norm()))
    series["raw"].append((cs, r)); series["coarse"].append((cs, c))
def smooth(v, k):
    return [sum(v[max(0, i - k + 1):i + 1]) / len(v[max(0, i - k + 1):i + 1]) for i in range(len(v))]
def cut(cs, v, P):
    m, mc, cnt = float("inf"), None, 0
    for c, x in zip(cs, v):
        if x < m: m, mc, cnt = x, c, 0
        else:
            cnt += 1
            if cnt >= P: return mc
    return None
for name in ("raw", "coarse"):
    for k in (1, 3):
        for P in (2, 3, 4):
            cuts = [cut(cs, smooth(v, k), P) for cs, v in series[name]]
            vals = sorted(x for x in cuts if x is not None); n0 = sum(1 for x in cuts if x is None)
            q = (vals[len(vals) // 4], vals[len(vals) // 2], vals[3 * len(vals) // 4]) if vals else (None,) * 3
            frac3 = sum(1 for x in vals if x <= 4) / max(1, len(cuts))
            print(f"{name:6s} smooth={k} patience={P}: cut chunk quartiles {q}  cut at chunk<=4: {100 * frac3:.0f}%  never: {n0}/{len(cuts)}", flush=True)
def cut_rise(cs, v, f):
    m = float("inf")
    for c, x in zip(cs, v):
        if m < float("inf") and x >= f * m:
            return c
        m = min(m, x)
    return None
for name in ("raw", "coarse"):
    for k in (1, 3):
        for f in (1.1, 1.2, 1.3, 1.5):
            cuts = [cut_rise(cs, smooth(v, k), f) for cs, v in series[name]]
            vals = sorted(x for x in cuts if x is not None); n0 = sum(1 for x in cuts if x is None)
            q = (vals[len(vals) // 4], vals[len(vals) // 2], vals[3 * len(vals) // 4]) if vals else (None,) * 3
            frac3 = sum(1 for x in vals if x <= 4) / max(1, len(cuts))
            print(f"{name:6s} smooth={k} rise x{f}: cut chunk quartiles {q}  cut at chunk<=4: {100 * frac3:.0f}%  never: {n0}/{len(cuts)}", flush=True)
