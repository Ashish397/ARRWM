import sys, numpy as np, collections
sys.argv = ["analyze.py", "res_proof"]
import analyze as A
import glob, os, json
D = A.D; meta_fb = json.load(open(f"{D}/real_fb/meta.json"))
# rebuild REAL like analyze.main (copy of its inner logic, simplified)
pool, ptag = [], []
for f in sorted(glob.glob(f"{D}/m/real/*_dino.npy")) + sorted(glob.glob(f"{D}/m/seed/*_dino.npy")):
    n = os.path.basename(f)[:-9]; e = np.load(f)
    tag = ("ride:" + meta_fb[n]["zarr"]) if n in meta_fb else ("ctx:" + n[5:]) if n.startswith("seed_") else A.TAGMAP.get(n, "vid:" + n)
    pool.append(e); ptag += [tag] * len(e)
pool = np.concatenate(pool).astype(np.float32); ptag = np.array(ptag)
REAL = {}
for f in sorted(glob.glob(f"{D}/m/real/*.cpu.csv")):
    n = os.path.basename(f)[:-8]; tag = ("ride:" + meta_fb[n]["zarr"]) if n in meta_fb else A.TAGMAP.get(n, "vid:" + n)
    c, fl, e = A.load("real", n); pf = A.per_frame(c, fl); t = c["t"]
    d = 1 - e @ pool.T; d[:, ptag == tag] = np.inf; pf["unreal"] = np.sort(d, 1)[:, :5].mean(1)
    skip = np.abs(t - meta_fb[n]["join_s"]) < 1.0 if n in meta_fb else None
    REAL[n] = (tag, {k: A.segs(t, v, skip if k in ("warp", "incons", "flow") else None) for k, v in pf.items()})
feats = A.REL + A.ABS
cnt = collections.Counter(); bysrc = collections.Counter(); tot = collections.Counter()
for n, (tg, s) in REAL.items():
    src = n.split("_")[0]
    for k in feats:
        v = np.concatenate([x[k][1:] for t2, x in REAL.values() if t2 != tg]); v = v[np.isfinite(v)]
        lo, hi = (v.min(), v.max()) if k in A.REL else (-np.inf, v.max())
        for i in range(1, 10):
            x = s[k][i]
            if np.isfinite(x):
                tot[k] += 1
                if not (lo <= x <= hi): cnt[k] += 1; bysrc[(src, k)] += 1
print("held-out out-of-range rate per measure (alpha 0):")
for k in feats: print(f"  {k:12s} {100 * cnt[k] / max(1, tot[k]):5.1f}%")
print("by source:", sorted(bysrc.items(), key=lambda x: -x[1])[:12])
