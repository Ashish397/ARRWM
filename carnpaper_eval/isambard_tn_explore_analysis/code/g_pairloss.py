#!/usr/bin/env python3
"""Does a CARN G predict each ride's OWN 2- vs 3-entry difference? For every matched pair (k2 input, k3 target, raw
latents, chunk >= 3) compare carn_stats_loss(G(k2), k3) with identity, per context; report the fraction of the per-pair
difference removed, overall and on the held-out contexts, plus the per-context distribution. Analysis only (Dec-08).
  python g_pairloss.py --pairs DIR --g G_SOURCE --holdout ...
"""
import argparse, os, sys
from collections import defaultdict
from pathlib import Path
import torch
import importlib.util as _ilu
_s = _ilu.spec_from_file_location("carn_fn_private", os.environ["CARN_FN_PATH"]); _m = _ilu.module_from_spec(_s); _s.loader.exec_module(_m)
StatsCARN, carn_stats_loss = _m.StatsCARN, _m.carn_stats_loss
ap = argparse.ArgumentParser(); ap.add_argument("--pairs", required=True); ap.add_argument("--g", required=True)
ap.add_argument("--holdout", nargs="*", default=[]); a = ap.parse_args()
src = torch.load(a.g, map_location="cpu", weights_only=False, mmap=True)
sd = src["reverse_noiser"] if "reverse_noiser" in src else src["state_dict"]
sd = {k.replace("module.", ""): v for k, v in sd.items()}
sp = "spatial_mlp.0.weight" in sd
G = StatsCARN(hidden_dim=int(sd["stats_mlp.0.weight"].shape[0]), spatial_grid=(tuple(sd["spatial_grid_hw"].tolist()) if sp else None),
              spatial_hidden=(int(sd["spatial_mlp.0.weight"].shape[0]) if sp else 128))
G.load_state_dict(sd, strict=True); G = G.cuda().eval()
per = defaultdict(lambda: [0.0, 0.0, 0]); rel = []
for f in sorted(Path(a.pairs).glob("*_k3.pt")):
    r3 = torch.load(f, map_location="cpu", weights_only=False); r2 = torch.load(str(f)[:-6] + "_k2.pt", map_location="cpu", weights_only=False)
    p3 = {int(p): i for i, p in enumerate(r3["positions"])}; p2 = {int(p): i for i, p in enumerate(r2["positions"])}
    for p in sorted(set(p3) & set(p2)):
        if p < 3: continue
        x2 = r2["raw"][p2[p]][None].cuda().float(); x3 = r3["raw"][p3[p]][None].cuda().float()
        with torch.no_grad():
            d = G(x2.bfloat16(), None, residual=False).float(); y = x2 + d
            l0 = float(carn_stats_loss(x2, x3)); l1 = float(carn_stats_loss(y, x3))
        c = per[r3["context_id"]]; c[0] += l0; c[1] += l1; c[2] += 1; rel.append(float(d.norm() / x2.norm()))
def show(name, keys):
    L0 = sum(per[k][0] for k in keys); L1 = sum(per[k][1] for k in keys)
    better = sum(1 for k in keys if per[k][1] < per[k][0])
    print(f"[gpair] {name}: contexts={len(keys)} loss identity {L0 / sum(per[k][2] for k in keys):.5f} -> G {L1 / sum(per[k][2] for k in keys):.5f} "
          f"({100 * (1 - L1 / L0):+.1f}% of the 2-vs-3 difference removed); G better on {better}/{len(keys)} rides", flush=True)
print(f"[gpair] G={a.g} mean relative change |G(x)-x|/|x| = {sum(rel) / len(rel):.4f}")
show("ALL", list(per)); h = [k for k in per if k in set(a.holdout)]
if h: show("HOLDOUT", h); show("NON-HOLDOUT", [k for k in per if k not in set(a.holdout)])
for k in sorted(per, key=lambda k: per[k][1] / per[k][0]):
    print(f"   {k:24s} {100 * (1 - per[k][1] / per[k][0]):+6.1f}%")
