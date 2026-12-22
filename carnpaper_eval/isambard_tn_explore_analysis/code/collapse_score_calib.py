#!/usr/bin/env python3
"""Collapse score per chunk vs the ride's real seed (Dec-08): per-channel latent mean / log-std of the chunk compared with the
real seed chunks' (z = |mu - mu_seed| / sd_seed, plus |log sd - log sd_seed|), averaged over channels. Printed per chunk for
the face-free rides whose collapse onset was read off the contact sheets, plus all-ride quantiles.
  python collapse_score_calib.py PAIRS_DIR"""
import json, os, sys, torch
from pathlib import Path
rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
def stats(x):  # x [F,C,H,W] -> per-channel mean, log sd
    m = x.mean(dim=(0, 2, 3)); s = x.std(dim=(0, 2, 3)).clamp_min(1e-6); return m, s.log()
def score(x, ref):
    m, ls = stats(x); m0, ls0 = ref
    return float(((m - m0).abs() / ls0.exp() + (ls - ls0).abs()).mean())
d = Path(sys.argv[1]); allv = {}; show = ["frodobots-m89", "frodobots-a20", "spatialvid-sample13", "frodobots-m30", "spatialvid-sample15", "frodobots-b36"]
onset = {"frodobots-m89": 33, "frodobots-a20": 30, "spatialvid-sample13": 21, "frodobots-m30": 36, "spatialvid-sample15": 33, "frodobots-b36": 27}
for f in sorted(d.glob("*_s0_k3.pt")):
    a = torch.load(f, map_location="cpu", weights_only=False); b = torch.load(str(f)[:-6] + "_k1.pt", map_location="cpu", weights_only=False)
    cid = a["context_id"]
    seed = torch.load(rows[cid]["bundle"], map_location="cpu", weights_only=False)["seed"].float()
    seed = seed.reshape(-1, *seed.shape[-3:])          # 9 real frames
    ref = stats(seed)
    pa = {int(p): i for i, p in enumerate(a["positions"])}; pb = {int(p): i for i, p in enumerate(b["positions"])}
    cs = sorted(set(pa) & set(pb)); sc = {}
    for c in cs:
        sc[c] = max(score(a["raw"][pa[c]].float(), ref), score(b["raw"][pb[c]].float(), ref))
        allv.setdefault(c, []).append(sc[c])
    if cid in show:
        print(f"{cid:22s} onset~{onset[cid]:2d}: " + " ".join(f"c{c}:{sc[c]:.2f}" for c in cs if c % 3 == 0), flush=True)
print("all rides median / p90 by chunk:")
for c in sorted(allv):
    if c % 3 == 0:
        t = torch.tensor(allv[c]); print(f"  c{c}: {t.median():.2f} / {torch.quantile(t, 0.9):.2f}")
