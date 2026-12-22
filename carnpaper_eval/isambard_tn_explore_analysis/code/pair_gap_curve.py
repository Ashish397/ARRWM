#!/usr/bin/env python3
"""3-chunk-entry minus 2-chunk-entry difference per chunk depth (Dec-08): for every matched pair (same ride, seed, chunk)
D = ||k3 - k2|| / ||k3|| on the raw latents (relative L2), and the stats distance carn_stats_loss(k2, k3). Prints, per chunk
position, the mean and the 10/50/90th percentiles over rides x seeds, and the fraction of rides already above several
candidate cutoffs. Used to calibrate the CARN depth cutoff.   python pair_gap_curve.py DIR [DIR ...]"""
import os, sys
from collections import defaultdict
from pathlib import Path
import torch
import importlib.util as _ilu
_s = _ilu.spec_from_file_location("fnp", os.environ["CARN_FN_PATH"]); _m = _ilu.module_from_spec(_s); _s.loader.exec_module(_m)
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--other", default="k2", help="k2 or k1")
ap.add_argument("--thresholds", nargs="*", type=float, default=[0.3, 0.5, 0.7])
A = ap.parse_args()
for d in A.dirs:
    D = defaultdict(list); S = defaultdict(list); RIDE = defaultdict(dict)
    for f in sorted(Path(d).glob("*_k3.pt")):
        r3 = torch.load(f, map_location="cpu", weights_only=False); of = Path(str(f)[:-6] + f"_{A.other}.pt")
        if not of.exists(): continue
        r2 = torch.load(of, map_location="cpu", weights_only=False)
        p3 = {int(p): i for i, p in enumerate(r3["positions"])}; p2 = {int(p): i for i, p in enumerate(r2["positions"])}
        for p in sorted(set(p3) & set(p2)):
            a3 = r3["raw"][p3[p]].float(); a2 = r2["raw"][p2[p]].float()
            D[p].append(float((a3 - a2).norm() / a3.norm())); S[p].append(float(_m.carn_stats_loss(a2[None], a3[None])))
            RIDE[f.stem[:-3]][p] = D[p][-1]
    print(f"=== {d}")
    print(f" chunk  n   relL2 mean  p10   p50   p90 | stats mean  p50 | frac relL2 > {' / '.join(map(str, A.thresholds))}")
    for p in sorted(D):
        t = torch.tensor(D[p]); s = torch.tensor(S[p]); q = torch.quantile(t, torch.tensor([0.1, 0.5, 0.9]))
        print(f" {p:5d} {len(t):3d}   {t.mean():.3f}   {q[0]:.3f} {q[1]:.3f} {q[2]:.3f} |  {s.mean():.4f}  {s.median():.4f} |"
              "  " + " / ".join(f"{(t > th).float().mean():.2f}" for th in A.thresholds), flush=True)
    # per-ride separation chunk: first chunk at which relL2 exceeds the threshold (and stays above for 2 chunks)
    for th in A.thresholds:
        sep = []
        for ride, dd in RIDE.items():
            ps = sorted(dd); hit = None
            for i, p in enumerate(ps):
                if dd[p] > th and (i + 1 == len(ps) or dd[ps[i + 1]] > th):
                    hit = p; break
            sep.append(hit)
        n_never = sum(1 for v in sep if v is None); vals = sorted(v for v in sep if v is not None)
        med = vals[len(vals) // 2] if vals else None
        print(f" separation at relL2>{th}: median chunk {med}, never separated {n_never}/{len(sep)}, "
              f"quartiles {vals[len(vals) // 4] if vals else None}..{vals[3 * len(vals) // 4] if vals else None}", flush=True)
