#!/usr/bin/env python3
"""Summarise band_spectrum.py outputs. Per tag: per time bin and octave band, median over contexts of
log2(generated band power / real band power) (0 = matches real; -1 = half the real energy), with a 95% context bootstrap
CI, plus the same for the spectral SHAPE (band power / total power: removes overall contrast). Paired A-B differences
use the same contexts.

  python band_summary.py DIR tagA [tagB ...] [--pair tagA tagB ...]
  (DIR/<tag>*.pt, several files per tag are merged, e.g. one per GPU)
"""
import sys
from pathlib import Path
import torch

BINS = [(0, 6), (6, 12), (12, 18), (18, 30), (30, 45), (45, 60.1)]
BAND_NAMES = ["1/128-1/64", "1/64-1/32", "1/32-1/16", "1/16-1/8", "1/8-1/4", "1/4-1/2"]


def load(d, tag):
    res = {}
    for f in sorted(Path(d).glob(f"{tag}__*.pt")):
        res.update(torch.load(f, weights_only=False))
    return res


def per_bin(res, shape=False):
    """-> {bin: {cid: tensor[NB] log2 ratio}}"""
    out = {b: {} for b in BINS}
    for cid, r in res.items():
        t = (torch.tensor(r["positions"], dtype=torch.float) - 3 + 1) * 0.75   # end time of chunk, s after seed
        gp, rp = r["power"].double(), r["real_power"].double()
        if shape:
            gp = gp / gp.sum(-1, keepdim=True); rp = rp / rp.sum()
        lr = torch.log2(gp / rp)
        for b in BINS:
            m = (t > b[0]) & (t <= b[1])
            if m.any():
                out[b][cid] = lr[m].mean(0)
    return out


def boot(x, n=2000, seed=0):  # x [N,NB] -> median, lo, hi over contexts
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, x.shape[0], (n, x.shape[0]), generator=g)
    meds = x[idx].median(dim=1).values
    return x.median(0).values, meds.quantile(0.025, dim=0), meds.quantile(0.975, dim=0)


def fmt(med, lo, hi):
    return "  ".join(f"{m:+.2f}[{l:+.2f},{h:+.2f}]" for m, l, h in zip(med.tolist(), lo.tolist(), hi.tolist()))


def table(name, pb):
    print(f"\n== {name}   log2(gen/real) per band (cycles/pixel): " + " | ".join(BAND_NAMES))
    for b in BINS:
        if not pb[b]:
            continue
        x = torch.stack(list(pb[b].values()))
        print(f"  {b[0]:>2}-{int(b[1]):<2}s n={x.shape[0]:2d}  " + fmt(*boot(x)))


def main():
    a = sys.argv[1:]
    d = a.pop(0)
    pairs = []
    if "--pair" in a:
        i = a.index("--pair"); pr = a[i + 1:]; a = a[:i]
        pairs = [(pr[j], pr[j + 1]) for j in range(0, len(pr) - 1, 2)]
    data = {t: load(d, t) for t in set(a) | {x for p in pairs for x in p}}
    for t in a:
        print(f"\n######## {t}: {len(data[t])} contexts")
        table(f"{t} band power", per_bin(data[t]))
        table(f"{t} spectral shape (contrast removed)", per_bin(data[t], shape=True))
        rc = torch.stack([r["real_coh"] for r in data[t].values()])
        gc = torch.cat([r["coh"] for r in data[t].values()])
        print("  temporal coherence per band, real seed median: " + " ".join(f"{v:.2f}" for v in rc.median(0).values.tolist()))
        print("  temporal coherence per band, generated median: " + " ".join(f"{v:.2f}" for v in gc.median(0).values.tolist()))
    for A, B in pairs:
        for shape in (False, True):
            pa, pbb = per_bin(data[A], shape), per_bin(data[B], shape)
            print(f"\n== PAIRED {A} minus {B} ({'shape' if shape else 'power'}), log2 units, paired by context")
            for b in BINS:
                cs = sorted(set(pa[b]) & set(pbb[b]))
                if not cs:
                    continue
                x = torch.stack([pa[b][c] - pbb[b][c] for c in cs])
                print(f"  {b[0]:>2}-{int(b[1]):<2}s n={len(cs):2d}  " + fmt(*boot(x)))


if __name__ == "__main__":
    main()
