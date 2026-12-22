#!/usr/bin/env python3
"""Latent texture collapse measures per chunk vs the real seed (Dec-08), printed for rides with visual collapse onsets.
 hf: fine-detail energy ratio  E|x - avgpool3(x)|^2 / same for seed (collapse = spiky dot-grid texture)
 mid: mid-scale structure ratio E|avgpool3(x) - avgpool15(x)|^2 / seed's (collapse = streaks / tunnel geometry)
 lf: coarse-structure ratio std(15x15-pooled latents) / seed's (collapse = washed-out haze -> low, or extreme contrast)"""
import json, os, sys, torch, torch.nn.functional as Fn
from pathlib import Path
rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
def meas(x):  # x [F,C,H,W]
    p3 = Fn.avg_pool2d(x, 3, 1, 1, count_include_pad=False); p15 = Fn.interpolate(Fn.adaptive_avg_pool2d(x, (4, 7)), size=x.shape[-2:], mode="bilinear", align_corners=False)
    return float((x - p3).pow(2).mean()), float((p3 - p15).pow(2).mean()), float(Fn.adaptive_avg_pool2d(x, (4, 7)).std())
onset = {"frodobots-m89": 33, "frodobots-a20": 30, "spatialvid-sample13": 21, "frodobots-m30": 36, "spatialvid-sample15": 33, "frodobots-b36": 27}
d = Path(sys.argv[1]); allr = {}
for f in sorted(d.glob("*_s0_k3.pt")):
    a = torch.load(f, map_location="cpu", weights_only=False); cid = a["context_id"]
    seed = torch.load(rows[cid]["bundle"], map_location="cpu", weights_only=False)["seed"].float().reshape(-1, 16, 60, 104)
    h0, m0, l0 = meas(seed)
    out = []
    for p, x in zip(a["positions"], a["raw"]):
        h, m, l = meas(x.float()); r = (h / h0, m / m0, l / l0); out.append((int(p), r)); allr.setdefault(int(p), []).append(r)
    if cid in onset:
        print(f"{cid:22s} onset~{onset[cid]}")
        for name, j in (("hf", 0), ("mid", 1), ("lf", 2)):
            print(f"   {name:4s} " + " ".join(f"c{p}:{r[j]:.2f}" for p, r in out if p % 3 == 0), flush=True)
