#!/usr/bin/env python3
"""CARN gates on the paper model (no training): structure of the paired-rollout gap CARN would learn.

Inputs: pairs/final_F/<ctx>_F_s<seed>_k{3,2}.pt from gen_latents.py (frame-locked noise; r1 = 3 real chunks,
r2 = 2 real chunks, i.e. CARN's training pair). For every context c, noise seed s and aligned chunk p (3..14):
    d = r2 - r1   (committed latents; CARN is identity in this model so committed == raw)
    g = rung0(r2) - rung0(r1)   (x0 prediction at the first, pure-noise rung: same noisy input, different history,
                                 i.e. Clean Forcing's history gap in x0 space)
Reports, by depth level (p - 2 = CARN level of the r2 member):
  G1  systematic fraction  alpha* = ||E_s d||^2 / (||E_s d||^2 + E_s||d - E_s d||^2)   (Clean Forcing Eq. 3, population
      moments over seeds) and a bias-corrected version (||mu||^2 estimated as (S||m||^2 - T)/(S-1)).
  G2  is r1 the less drifted member? distance of per-channel mean / std / TV to the real seed statistics, r1 vs r2.
  G4  size: ||d|| / ||r1||, against CARN's per-commit cap alpha * 1.5% = 0.0019.
  Structure: excess kurtosis of d; share of ||E_s d||^2 that is a per-(frame, channel) constant (what a mean
      shift could fix) and that a per-(frame, channel) affine map of r2 could fix (oracle, fitted on the target).
"""
import glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("pairs") / "final_F")
files = sorted(glob.glob(str(D / "*_k3.pt")))
by_ctx = defaultdict(dict)
for f in files:
    m = re.match(r"(.+)_F_s(\d+)_k3\.pt", Path(f).name)
    f2 = f.replace("_k3.pt", "_k2.pt")
    if m and Path(f2).exists():
        by_ctx[m.group(1)][int(m.group(2))] = (f, f2)


def stats(x):  # x [3,16,H,W] float
    mu = x.mean(dim=(0, 2, 3))
    sd = x.std(dim=(0, 2, 3))
    tv = (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()
    return mu, sd, tv


rec = defaultdict(list)       # level -> list of dicts
for ctx, seeds in sorted(by_ctx.items()):
    if len(seeds) < 2:
        continue
    loaded = {s: (torch.load(a, weights_only=False), torch.load(b, weights_only=False)) for s, (a, b) in seeds.items()}
    any1, any2 = next(iter(loaded.values()))
    real = any1["real_seed"].float()                       # [9,16,H,W]
    rmu, rsd, rtv = stats(real.view(3, 3, 16, *real.shape[-2:]).flatten(0, 1))
    pos1, pos2 = any1["positions"], any2["positions"]
    for p in pos1:
        i1, i2 = pos1.index(p), pos2.index(p)
        ds, gs, n1, s1, s2 = [], [], [], [], []
        for s, (a, b) in loaded.items():
            x1, x2 = a["committed"][i1].float(), b["committed"][i2].float()
            ds.append(x2 - x1); n1.append(x1.norm().item())
            if a["rung0"] is not None:
                gs.append(b["rung0"][i2].float() - a["rung0"][i1].float())
            s1.append(stats(x1)); s2.append(stats(x2))
        dd = torch.stack(ds)                                # [S,3,16,H,W]
        S = dd.shape[0]
        m = dd.mean(0)
        T = (dd ** 2).sum(dim=(1, 2, 3, 4)).mean().item()
        M2 = (m ** 2).sum().item()
        var = T - M2
        row = {"ctx": ctx, "p": p, "S": S, "rel_size": float(np.mean([d.norm().item() for d in ds]) / np.mean(n1)),
               "alpha_star": M2 / (M2 + var) if T > 0 else np.nan,
               "alpha_star_bc": max(0.0, (S * M2 - T) / (S - 1)) / T if T > 0 else np.nan}
        if gs:
            gg = torch.stack(gs); gm = gg.mean(0)
            GT = (gg ** 2).sum(dim=(1, 2, 3, 4)).mean().item(); GM = (gm ** 2).sum().item()
            row["alpha_star_rung0"] = GM / GT if GT > 0 else np.nan
            row["rel_size_rung0"] = float(np.mean([g.norm().item() for g in gs]) / np.mean(n1))
        flat = dd.flatten()
        z = (flat - flat.mean()) / flat.std()
        row["excess_kurtosis"] = float((z ** 4).mean() - 3)
        # share of the systematic part that is a per-(frame, channel) constant
        const = m.mean(dim=(2, 3), keepdim=True).expand_as(m)
        row["mean_shift_share"] = (const ** 2).sum().item() / M2 if M2 > 0 else np.nan
        # oracle per-(frame, channel) affine map of the seed-averaged r2 onto the seed-averaged target
        x2m = torch.stack([loaded[s][1]["committed"][i2].float() for s in loaded]).mean(0)
        xc = x2m - x2m.mean(dim=(2, 3), keepdim=True)
        mc = m - m.mean(dim=(2, 3), keepdim=True)
        beta = (xc * mc).sum(dim=(2, 3), keepdim=True) / (xc ** 2).sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)
        fit = m.mean(dim=(2, 3), keepdim=True) + beta * xc
        row["affine_share"] = 1 - ((m - fit) ** 2).sum().item() / M2 if M2 > 0 else np.nan
        # G2: distance to real seed statistics
        for tag, st in (("r1", s1), ("r2", s2)):
            row[f"{tag}_mean_dist"] = float(np.mean([(x[0] - rmu).norm().item() for x in st]))
            row[f"{tag}_std_dist"] = float(np.mean([(x[1] - rsd).norm().item() for x in st]))
            row[f"{tag}_tv_ratio"] = float(np.mean([(x[2] / rtv).item() for x in st]))
        rec[p - 2].append(row)

cap = 0.125 * 0.015
print(f"contexts with >=2 seeds: {sum(len(v) >= 2 for v in by_ctx.values())}; seeds per context: {sorted({len(v) for v in by_ctx.values()})}")
print(f"CARN per-commit cap (alpha * max relative shift) = {cap:.4f}\n")
keys = ["rel_size", "alpha_star", "alpha_star_bc", "alpha_star_rung0", "rel_size_rung0", "excess_kurtosis",
        "mean_shift_share", "affine_share", "r1_mean_dist", "r2_mean_dist", "r1_std_dist", "r2_std_dist", "r1_tv_ratio", "r2_tv_ratio"]
hdr = "level " + " ".join(f"{k[:16]:>16s}" for k in keys)
print(hdr)
summary = {}
for lvl in sorted(rec):
    rows = rec[lvl]
    vals = {k: float(np.nanmedian([r.get(k, np.nan) for r in rows])) for k in keys}
    summary[lvl] = vals
    print(f"{lvl:5d} " + " ".join(f"{vals[k]:16.4f}" for k in keys))
allrows = [r for v in rec.values() for r in v]
print("\nall levels (median over context x position):")
for k in keys:
    print(f"  {k:18s} {np.nanmedian([r.get(k, np.nan) for r in allrows]):.4f}")
print("  share of (ctx,pos) where r2 is farther than r1 from real channel means:",
      f"{np.mean([r['r2_mean_dist'] > r['r1_mean_dist'] for r in allrows]):.3f}")
out = Path(__file__).with_name("g1_summary.json")
out.write_text(json.dumps({"by_level": summary, "n_rows": len(allrows)}, indent=1))
print("wrote", out)
