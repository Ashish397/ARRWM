#!/usr/bin/env python3
"""TN-statistics curves to 60 s for the paper model (output of gen_long.py).

For each generated chunk, relative to the context's REAL seed clip (3 chunks, 2.25 s), per context:
  mean_dist  ||mu_chunk - mu_real|| / ||sd_real||   (channel-mean drift, in units of the real per-channel spread)
  std_ratio  mean_c(sd_chunk / sd_real)             (contrast / variance: <1 = washing out, >1 = blowing up)
  tv_ratio   tv_chunk / tv_real                     (spatial texture energy: <1 = blur, >1 = sharpening/noise)
Reported per time bin (seconds after the seed) as median and IQR over contexts, plus the share of contexts
beyond fixed bands (mean_dist > 0.5, std_ratio outside [0.8, 1.25], tv_ratio outside [0.8, 1.25]).
The model was trained with TN on rollouts that reach ~12 s of generation in the panel horizon; this asks whether the
statistics stay put beyond that.
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import torch

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("long") / "final_F_long")
USE_RAW = len(sys.argv) > 2 and sys.argv[2] == "raw"   # stats of the model's own prediction, before commit corrections
files = sorted(glob.glob(str(D / "*_long.pt")))
per = {"mean_dist": [], "std_ratio": [], "tv_ratio": []}
ds_of = []
secs = None
for f in files:
    r = torch.load(f, weights_only=False)
    rs = r["real_std"].clamp_min(1e-6)
    mu_, sd_, tv_ = (r["raw_pred_mean"], r["raw_pred_std"], r["raw_pred_tv"]) if USE_RAW else (r["mean"], r["std"], r["tv"])
    per["mean_dist"].append(((mu_ - r["real_mean"]).norm(dim=1) / rs.norm()).numpy())
    per["std_ratio"].append((sd_ / rs).mean(dim=1).numpy())
    per["tv_ratio"].append((tv_ / r["real_tv"]).numpy())
    ds_of.append(r["dataset"])
    secs = (np.array(r["positions"]) - 2) * r["chunk_seconds"]  # end time of each chunk after the seed
n = len(files)
print(f"contexts: {n}  datasets: {sorted(set(ds_of))}")
if n == 0:
    sys.exit()
A = {k: np.stack(v) for k, v in per.items()}            # [ctx, chunk]
bins = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 18), (18, 24), (24, 30), (30, 40), (40, 50), (50, 60)]
band = {"mean_dist": lambda x: x > 0.5, "std_ratio": lambda x: (x < 0.8) | (x > 1.25),
        "tv_ratio": lambda x: (x < 0.8) | (x > 1.25)}
out = {"n_contexts": n, "bins": []}
print(f"{'seconds':>9s} | " + " | ".join(f"{k:^30s}" for k in A))
print(f"{'':>9s} | " + " | ".join(f"{'median [IQR]':>20s} {'out-band':>9s}" for _ in A))
for lo, hi in bins:
    m = (secs > lo) & (secs <= hi)
    if not m.any():
        continue
    row = {"from_s": lo, "to_s": hi}
    cells = []
    for k, x in A.items():
        v = x[:, m].mean(axis=1)                              # per-context mean within the bin
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ob = float(band[k](x[:, m]).mean())
        row[k] = {"median": float(med), "q1": float(q1), "q3": float(q3), "share_out_of_band": ob}
        cells.append(f"{med:7.3f} [{q1:5.2f},{q3:5.2f}] {100*ob:7.1f}%")
    out["bins"].append(row)
    print(f"{lo:3d}-{hi:3d} s | " + " | ".join(cells))
by_ds = {}
for ds in sorted(set(ds_of)):
    idx = [i for i, d in enumerate(ds_of) if d == ds]
    late = secs > (30 if secs.max() > 45 else 12)
    by_ds[ds] = {k: float(np.median(A[k][idx][:, late].mean(axis=1))) for k in A}
out["by_dataset_late_median"] = by_ds
print("\nby dataset, late window (>30 s for 60 s runs, >12 s for 30 s runs) median:", json.dumps(by_ds, indent=None))
name = "long_summary.json" if D.name == "final_F_long" else f"long_summary_{D.name}{'_raw' if USE_RAW else ''}.json"
Path(__file__).with_name(name).write_text(json.dumps(out, indent=1))
print("wrote", name)
