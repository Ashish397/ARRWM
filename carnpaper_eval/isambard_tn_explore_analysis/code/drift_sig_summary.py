#!/usr/bin/env python3
"""Pool drift_signature.py rows (several rows*.json) and report the k2-minus-k3 signature with a context-cluster bootstrap.
Unit = one (context, noise seed) pair; per unit the median over its aligned frames; then mean over units, 95% CI by resampling
CONTEXTS (all seeds of a context together). Also by chunk range and by dataset.   python drift_sig_summary.py DIR
"""
import glob, json, sys
import numpy as np

BAND = ["64-128", "32-64", "16-32", "8-16", "4-8", "2-4"]
rows = [r for f in sorted(glob.glob(sys.argv[1] + "/rows*.json")) for r in json.load(open(f))]
ok = [r for r in rows if "bands" in r]
for r in ok:
    r["ctx0"] = r["ctx"].rsplit("_s", 1)[0]
    for i, b in enumerate(BAND):
        r["band_" + b] = r["bands"][i]
    r["mean255"] = r["mean"] * 255
KEYS = ["mean255", "std", "sat", "a", "b", "lapvar"] + ["band_" + b for b in BAND]
LABEL = {"mean255": "brightness(/255)", "std": "contrast(log2)", "sat": "saturation(log2)", "a": "a*", "b": "b*",
         "lapvar": "sharpness(log2)", **{"band_" + b: f"{b}px(log2)" for b in BAND}}


def report(sel, title):
    units = {}
    for r in sel:
        units.setdefault((r["ctx0"], r["ctx"]), []).append(r)
    if not units:
        return
    ctxs = sorted(set(k[0] for k in units))
    per = {k: {q: np.median([r[q] for r in v]) for q in KEYS} for k, v in units.items()}
    rng = np.random.default_rng(0)
    print(f"\n== {title}: frames={len(sel)} units={len(units)} contexts={len(ctxs)}")
    for q in KEYS:
        vals = np.array([per[k][q] for k in units])
        m = vals.mean()
        boots = []
        for _ in range(2000):
            cs = rng.choice(ctxs, len(ctxs))
            v = [per[k][q] for c in cs for k in units if k[0] == c]
            boots.append(np.mean(v))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        frac = np.mean(vals > 0)
        flag = " *" if (lo > 0 or hi < 0) else ""
        print(f"  {LABEL[q]:18s} {m:+.4f} [{lo:+.4f},{hi:+.4f}]  units k2>k3: {frac:.2f}{flag}")


print(f"rows={len(rows)} aligned={len(ok)} ({len(ok)/max(1,len(rows)):.2f})")
for c in range(3, 15):
    n = [r for r in rows if r["chunk"] == c]
    print(f" chunk {c:2d}: aligned {sum('bands' in r for r in n)}/{len(n)}  median NCC {np.median([r['ncc'] for r in n]):.3f}")
report(ok, "ALL aligned frames (k2 = one more generated step, minus k3)")
for lo, hi in ((3, 5), (6, 9), (10, 14)):
    report([r for r in ok if lo <= r["chunk"] <= hi], f"chunks {lo}-{hi}")
for ds in ("ego4d", "frodobots", "sekai", "spatialvid"):
    report([r for r in ok if r["ctx0"].startswith(ds)], f"dataset {ds}")
