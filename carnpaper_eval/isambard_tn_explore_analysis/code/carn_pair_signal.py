#!/usr/bin/env python3
"""How much of the 2- vs 3-real-seed-chunk entry difference is SYSTEMATIC (the same for every ride) and therefore
learnable by a CARN, vs ride-specific (content divergence)? Analysis only (Dec-08).

For each matched pair (k2 = r2 input, k3 = r1 target, same ride / seed / chunk position p >= 3, raw ladder endpoints):
per-(frame, channel) mean and log-std, and the same on a 4x6 region grid. Over the TRAIN contexts:
  systematic shift  d = mean over pairs of (stat_k3 - stat_k2)   (per channel; per channel x region)
  consistency       t = d / (sd / sqrt(n_contexts))   using per-context averages (rides are the unit)
Then on the HOLDOUT contexts, apply the constant correction (global, and global + region) to k2 and report
carn_stats_loss vs identity -- i.e. what an ideal input-independent CARN would gain -- overall and by depth.

  python carn_pair_signal.py --pairs DIR --holdout ... [--val-contexts ...]
"""
import argparse, os, sys
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as Fn

if os.environ.get("CARN_FN_PATH"):
    import importlib.util as _ilu
    _s = _ilu.spec_from_file_location("carn_fn_private", os.environ["CARN_FN_PATH"]); _m = _ilu.module_from_spec(_s)
    _s.loader.exec_module(_m); carn_stats_loss = _m.carn_stats_loss
else:
    sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
    from model.forward_noiser import carn_stats_loss  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", required=True); ap.add_argument("--holdout", nargs="+", required=True)
ap.add_argument("--val-contexts", nargs="*", default=[]); ap.add_argument("--grid", default="4x6")
a = ap.parse_args()
grid = tuple(int(v) for v in a.grid.split("x"))
hold = set(a.holdout); excl = hold | set(a.val_contexts)


def stats(x):   # x [3,16,H,W] fp32 -> global mean/logsd [3,16], region mean/logsd [3,16,gh,gw]
    m = x.mean((-2, -1)); ls = 0.5 * torch.log(x.var((-2, -1), unbiased=False).clamp_min(1e-8))
    rm = Fn.adaptive_avg_pool2d(x, grid); rv = (Fn.adaptive_avg_pool2d(x * x, grid) - rm * rm).clamp_min(1e-8)
    return m, ls, rm, 0.5 * torch.log(rv)


pairs = []   # (cid, seed, p, k2 raw, k3 raw)
for f in sorted(Path(a.pairs).glob("*_k3.pt")):
    g = Path(str(f)[:-6] + "_k2.pt")
    if not g.exists():
        continue
    r3 = torch.load(f, map_location="cpu", weights_only=False); r2 = torch.load(g, map_location="cpu", weights_only=False)
    assert r3["context_id"] == r2["context_id"] and r3["seed_index"] == r2["seed_index"]
    p3 = {int(p): i for i, p in enumerate(r3["positions"])}; p2 = {int(p): i for i, p in enumerate(r2["positions"])}
    for p in sorted(set(p3) & set(p2)):
        if p >= 3:
            pairs.append((r3["context_id"], int(r3["seed_index"]), p, r2["raw"][p2[p]].float(), r3["raw"][p3[p]].float()))
print(f"[sig] pairs={len(pairs)} contexts={len({c for c, *_ in pairs})}", flush=True)
D = []
for cid, s, p, x2, x3 in pairs:
    s2, s3 = stats(x2), stats(x3)
    D.append((cid, p, [b - c for b, c in zip(s3, s2)]))   # k3 - k2: what the correction must add


def ctx_avg(rows, j):
    by = defaultdict(list)
    for cid, p, d in rows:
        by[cid].append(d[j])
    return torch.stack([torch.stack(v).mean(0) for v in by.values()])   # [n_ctx, ...]


train = [r for r in D if r[0] not in excl]
names = ["mean", "logstd", "region_mean", "region_logstd"]
for bucket, (lo, hi) in {"all": (3, 99), "chunks 3-5": (3, 5), "chunks 6-9": (6, 9), "chunks 10-14": (10, 14)}.items():
    rows = [r for r in train if lo <= r[1] <= hi]
    if not rows:
        continue
    out = []
    for j, n in enumerate(names):
        cav = ctx_avg(rows, j)                              # per-context average shift
        d = cav.mean(0); se = cav.std(0) / cav.shape[0] ** 0.5
        t = (d / se.clamp_min(1e-12)).abs()
        pairsd = torch.stack([r[2][j] for r in rows]).std(0)  # per-pair spread
        out.append(f"{n}: |shift| {d.abs().mean():.4f} pair-sd {pairsd.mean():.4f} ratio {(d.abs().mean() / pairsd.mean()):.3f} "
                   f"|t|>2.5 in {100 * (t > 2.5).float().mean():.0f}% of entries")
    print(f"[sig] TRAIN {bucket} n_ctx={len({r[0] for r in rows})} n_pairs={len(rows)}\n    " + "\n    ".join(out), flush=True)

# constant (input-independent) correction learned on train contexts, all depths and per depth bucket
def corr_from(rows):
    return [torch.stack([r[2][j] for r in rows]).mean(0) for j in range(4)]


def apply(x2, c, spatial):
    dm, dls, drm, drls = c                                   # [3,16] , [3,16,gh,gw]
    m = x2.mean((-2, -1), keepdim=True)
    y = m + dm[..., None, None] + torch.exp(dls)[..., None, None] * (x2 - m)
    if spatial:
        H, W = x2.shape[-2:]
        rm = Fn.adaptive_avg_pool2d(y, grid)
        up = lambda t: Fn.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)  # noqa: E731
        # region residual shift after the global one (remove the global part so it is not applied twice)
        drm_r = drm - dm[..., None, None]; drls_r = drls - dls[..., None, None]
        y = y + up(drm_r) + (torch.exp(up(drls_r)) - 1) * (y - up(rm))
    return y


C_all = corr_from(train)
C_b = {k: corr_from([r for r in train if lo <= r[1] <= hi]) for k, (lo, hi) in
       {"3-5": (3, 5), "6-9": (6, 9), "10-14": (10, 14)}.items()}
bk = lambda p: "3-5" if p <= 5 else ("6-9" if p <= 9 else "10-14")  # noqa: E731
res = defaultdict(lambda: defaultdict(list))
for cid, s, p, x2, x3 in pairs:
    if cid not in hold:
        continue
    L = lambda y: float(carn_stats_loss(y[None], x3[None], cov_weight=1.0, spatial_grid=grid, spatial_weight=1.0))  # noqa: E731
    for tag, y in (("identity", x2), ("const_global", apply(x2, C_all, False)), ("const_spatial", apply(x2, C_all, True)),
                   ("const_spatial_bydepth", apply(x2, C_b[bk(p)], True))):
        res[bk(p)][tag].append(L(y)); res["all"][tag].append(L(y))
print("[sig] HOLDOUT carn_stats_loss (lower = closer to the 3-chunk-entry rollout), constant correction from train:", flush=True)
for b in ("all", "3-5", "6-9", "10-14"):
    base = sum(res[b]["identity"]) / len(res[b]["identity"])
    line = "  ".join(f"{t} {sum(v) / len(v):.5f} ({100 * (1 - sum(v) / len(v) / base):+.1f}%)" for t, v in res[b].items())
    print(f"  depth {b} (n={len(res[b]['identity'])}): {line}", flush=True)
