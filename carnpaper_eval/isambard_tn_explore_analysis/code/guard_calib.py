#!/usr/bin/env python3
"""Dec-08 guard calibration: per chunk, the A3.2 aligned relative residual ||warp(x3)-x1||/||x1|| (model/carn_align.estimate_align,
the exact training measure) between the 3-real-chunk-entry and 1-real-chunk-entry rollouts of the same ride (shared noise),
on the 6 rides whose collapse onset was marked by eye. CPU only.  python guard_calib.py PAIRS_DIR OUT.json"""
import json, sys, torch
sys.path.insert(0, "/scratch/u6ye/as1748.u6ye/ARRWM")
from model.carn_align import estimate_align
torch.set_num_threads(16)
ONSET = {"frodobots-m89": 33, "frodobots-a20": 30, "spatialvid-sample13": 21, "frodobots-m30": 36, "spatialvid-sample15": 33, "frodobots-b36": 27}
P, out = sys.argv[1], sys.argv[2]
res = {}
for cid, on in ONSET.items():
    r3 = torch.load(f"{P}/{cid}_F_s0_k3.pt", map_location="cpu", weights_only=False)
    r1 = torch.load(f"{P}/{cid}_F_s0_k1.pt", map_location="cpu", weights_only=False)
    p3 = {int(p): i for i, p in enumerate(r3["positions"])}; p1 = {int(p): i for i, p in enumerate(r1["positions"])}
    cs = sorted(set(p3) & set(p1)); rr = {}
    for c in cs:
        x3 = r3["raw"][p3[c]].float().reshape(1, -1, *r3["raw"][p3[c]].shape[-3:])
        x1 = r1["raw"][p1[c]].float().reshape(1, -1, *r1["raw"][p1[c]].shape[-3:])
        s, tx, ty, r = estimate_align(x3, x1)
        rr[c] = round(float(r[0]), 4)
    res[cid] = {"onset": on, "residual": rr}
    pre = [v for c, v in rr.items() if c < on - 3]; post = [v for c, v in rr.items() if c >= on]
    print(f"{cid}: onset {on}  before(<{on-3}) median {sorted(pre)[len(pre)//2]:.3f} max {max(pre):.3f}  "
          f"at/after onset median {sorted(post)[len(post)//2] if post else float('nan'):.3f}  "
          f"series {' '.join(f'{c}:{v:.2f}' for c, v in rr.items())}", flush=True)
json.dump(res, open(out, "w"), indent=1)
