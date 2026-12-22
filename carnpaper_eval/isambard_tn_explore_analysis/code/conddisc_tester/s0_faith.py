#!/usr/bin/env python3
"""Stage 0b / Stage 2: scene-faithfulness metrics on 60 s RANDSEG rollouts (gen_long outputs) vs REAL futures.

  extract:  python s0_faith.py extract OUT --sources real es_init es_r1d_s600 ... --shard i --nshard 4 [--index JSON]
  summary:  python s0_faith.py summary OUT --sources real es_init ... --compare A:B [A:B ...] [--primary-block 2]

Rides: FrodoBots eval rows whose zarr holds the full 60 s real future (17 of the 19 in evalset_dec12; the 9 non-FrodoBots
contexts and fb-street-20240322202353 / fb-indoor-20240312073101 have no real future and are excluded everywhere so
every number has the same n). Decoding: decode_video, true 6 preceding zarr latents as context (never cold).
Per (source, ride) it stores, for each 15 s block, 16 frames (j = 16*lo + 15k) and their partners j+4 (one latent later):
DINOv2-L CLS (raw), CLIP image embeddings, pixel motion. Seeds (8 frames of the real 9-latent seed) are stored under
`real`. Nothing is rendered; no frame leaves the node.

Metric definitions (exact; e(x) = normalize(phi(x) - mu_ref), phi = DINOv2-L CLS, mu_ref = mean phi over all real seed
and real-future sample frames of the rides, saved once in OUT/mu_ref.pt and reused):
  E_i        = normalize(mean_{8 seed frames} e(x))                      (context embedding of ride i)
  F^s_{i,b}  = normalize(mean_{16 frames of block b} e(x))               (source s = rollout tag or `real`)
  S^s_{ijb}  = <F^s_{i,b}, E_j>
  OCM^s_{ib} = S^s_{iib} - mean_{j != i} S^s_{ijb}                       own-context margin (PRIMARY, continuous)
  R^s_{ib}   = 1 + #{j != i : S^s_{ijb} > S^s_{iib}};  top1 = mean_i [R = 1];  MRR = mean_i 1/R
  FLIP^s_{ib}= fraction of the 16 frames whose CLIP group != g_i, g_i = majority CLIP group of ride i's 8 seed frames
  G2B / B2G  = mean over rides with g_i = green (built) of the fraction of frames classified built (green)
  TV^s_b     = 0.5 * sum_g |p^s_b(g) - p^real_b(g)|  (pooled group histograms; real futures as reference)
  MOT^s_{ib} = mean_k (1 - <e(x_j), e(x_{j+4})>)   (DINO motion over one latent = 0.25 s);  PMOT = mean |x_{j+4}-x_j| / 255
  MR^s_b     = mean_i MOT^s_{ib} / mean_i MOT^real_{ib}   (ratio of means, paired bootstrap)
  HUG^s_{ib} = S^s_{iib} - S^real_{iib}   (context-hugging gap; > 0 = closer to its own seed than the real future is)
Paired comparisons A:B report mean_i(X^B_i - X^A_i) with a 10 000-resample ride-level bootstrap 95% CI (seed 0).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["extract", "summary"])
ap.add_argument("out")
ap.add_argument("--sources", nargs="+", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--index", default=str(C.EVAL_INDEX))
ap.add_argument("--long-root", nargs="+", default=[str(C.A / "out/long")], help="searched in order (extra-ride rollouts live in a separate root)")
ap.add_argument("--compare", nargs="*", default=[])
ap.add_argument("--primary-block", type=int, default=None, help="index into BLOCKS of the pre-registered primary block")
a = ap.parse_args()
out = Path(a.out)
(out / "emb").mkdir(parents=True, exist_ok=True)
rows = C.eval_rows(with_future=True, index=a.index)
dev = "cuda"


def sample_idx():
    j = [jj for lo, hi in C.BLOCKS for jj in C.block_frames(lo, hi)]
    return np.array(j), np.array(j) + 4


def extract():
    vae = C.load_vae(dev)
    dino, clip = C.Dino(dev), C.Clip(dev)
    jobs = [(s, r) for s in a.sources for r in rows]
    jobs = jobs[a.shard::a.nshard]
    J0, J1 = sample_idx()
    for s, r in jobs:
        f = out / "emb" / f"{s}__{r['context_id']}.pt"
        if f.exists():
            continue
        off = int(r["offset"])
        ctx = C.zlat(r["zarr"], off - 6, off)
        seed = C.zlat(r["zarr"], off, off + C.SEED_LAT)
        rec = {"context_id": r["context_id"], "source": s, "scene": r.get("scene")}
        if s == "real":
            fut = C.zlat(r["zarr"], off + C.SEED_LAT, off + C.SEED_LAT + C.FUT_LAT)
            fr = C.decode_stream(vae, torch.cat([seed, fut]), ctx, dev)
        else:
            cands = [Path(lr) / s / f"{r['context_id']}_RANDSEG_s0_long.pt" for lr in a.long_root]
            p = next((c for c in cands if c.exists()), cands[0])
            if not p.exists():
                print(f"[faith] MISSING {p}", flush=True)
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            com = d["committed"].float().reshape(-1, *seed.shape[-3:])
            assert int(com.shape[0]) == C.FUT_LAT, com.shape
            bseed = torch.load(r["bundle"], map_location="cpu", weights_only=False)["seed"].float()
            bseed = bseed.reshape(-1, *seed.shape[-3:])
            if not torch.allclose(bseed, seed, atol=1e-2, rtol=1e-2):        # bundle seed is fp16
                raise RuntimeError(f"bundle seed != zarr[{off}:{off + 9}] for {r['context_id']}")
            fr = C.decode_stream(vae, torch.cat([bseed, com]), ctx, dev)
        n_seed_fr = 4 * C.SEED_LAT
        gen = fr[n_seed_fr:]
        assert len(gen) == 4 * C.FUT_LAT, len(gen)
        x0 = C.u8_to_pm1(gen[J0], dev)
        x1 = C.u8_to_pm1(gen[J1], dev)
        rec["dino"] = dino(x0).cpu()
        rec["dino_next"] = dino(x1).cpu()
        rec["clip"] = clip.embed(x0).cpu()
        rec["pmot"] = (x1 - x0).abs().mean(dim=(1, 2, 3)).cpu() * 127.5          # mean |dx| in /255 units
        if s == "real":
            si = np.linspace(4, n_seed_fr - 1, 8).astype(int)                     # skip the first latent's frames
            xs = C.u8_to_pm1(fr[si], dev)
            rec["seed_dino"] = dino(xs).cpu()
            rec["seed_clip"] = clip.embed(xs).cpu()
        rec["clip_kind"] = clip.kind
        torch.save(rec, f)
        print(f"[faith] {s} {r['context_id']} done", flush=True)


def summary():
    srcs = a.sources
    if "real" not in srcs:
        srcs = ["real"] + srcs
    E = {}
    for s in srcs:
        for r in rows:
            f = out / "emb" / f"{s}__{r['context_id']}.pt"
            if f.exists():
                E[(s, r["context_id"])] = torch.load(f, weights_only=False)
    ids = [r["context_id"] for r in rows if all((s, r["context_id"]) in E for s in srcs)]
    miss = [r["context_id"] for r in rows if r["context_id"] not in ids]
    print(f"rides with every source: n={len(ids)}" + (f" (dropped {miss})" if miss else ""))
    nb, nk = len(C.BLOCKS), C.NK
    # fixed centring reference from REAL frames only (seed + futures), saved and reused across stages
    mref_f = out / "mu_ref.pt"
    if mref_f.exists():
        mu = torch.load(mref_f)
    else:
        mu = torch.cat([torch.cat([E[("real", i)]["seed_dino"], E[("real", i)]["dino"]]) for i in ids]).mean(0)
        torch.save(mu, mref_f)
    e = lambda v: F.normalize(v.float() - mu, dim=-1)
    Ectx = torch.stack([F.normalize(e(E[("real", i)]["seed_dino"]).mean(0), dim=0) for i in ids])     # [n, D]
    clip_T = C.GROUPS
    # seed group by CLIP: need text embeddings -> recompute group from stored image embeddings with a fresh Clip on CPU?
    # (cheap: the text tower is only needed once; use the GPU if present)
    clip = C.Clip("cuda" if torch.cuda.is_available() else "cpu")
    g_seed = {}
    for i in ids:
        gg = clip.group(E[("real", i)]["seed_clip"]).tolist()
        g_seed[i] = Counter(gg).most_common(1)[0][0]
    cap = {r["context_id"]: C.GROUP.get(r.get("scene") or "", "?") for r in rows}
    print("seed CLIP group vs caption group:", {i: (clip_T[g_seed[i]], cap[i]) for i in ids})
    agree = np.mean([clip_T[g_seed[i]] == cap[i] for i in ids])
    print(f"CLIP seed-group agreement with caption group: {agree:.0%} (n={len(ids)}); clip={clip.kind}")
    M = {}
    for s in srcs:
        F_ = {}
        for bi in range(nb):
            F_[bi] = torch.stack([F.normalize(e(E[(s, i)]["dino"][bi * nk:(bi + 1) * nk]).mean(0), dim=0) for i in ids])
        S = {bi: F_[bi] @ Ectx.T for bi in range(nb)}                                    # [n, n]
        n = len(ids)
        off = ~torch.eye(n, dtype=torch.bool)
        res = {"ocm": np.zeros((n, nb)), "rank": np.zeros((n, nb)), "own": np.zeros((n, nb)), "flip": np.zeros((n, nb)),
               "mot": np.zeros((n, nb)), "pmot": np.zeros((n, nb)), "hist": np.zeros((nb, len(clip_T)))}
        for bi in range(nb):
            Sb = S[bi]
            own = Sb.diag()
            res["own"][:, bi] = own.numpy()
            res["ocm"][:, bi] = (own - (Sb * off).sum(1) / (n - 1)).numpy()
            res["rank"][:, bi] = (1 + ((Sb > own[:, None]) & off).sum(1)).numpy()
            for k, i in enumerate(ids):
                sl = slice(bi * nk, (bi + 1) * nk)
                gr = clip.group(E[(s, i)]["clip"][sl])
                res["flip"][k, bi] = float((gr != g_seed[i]).float().mean())
                for gv in gr.tolist():
                    res["hist"][bi, gv] += 1
                d0, d1 = e(E[(s, i)]["dino"][sl]), e(E[(s, i)]["dino_next"][sl])
                res["mot"][k, bi] = float((1 - (d0 * d1).sum(1)).mean())
                res["pmot"][k, bi] = float(E[(s, i)]["pmot"][sl].mean())
            res["hist"][bi] /= max(res["hist"][bi].sum(), 1)
        res["g2b"] = [np.mean([res_flipdir(E, s, i, bi, clip, nk, "green", "built", clip_T) for i in ids
                               if clip_T[g_seed[i]] == "green"] or [np.nan]) for bi in range(nb)]
        res["b2g"] = [np.mean([res_flipdir(E, s, i, bi, clip, nk, "built", "green", clip_T) for i in ids
                               if clip_T[g_seed[i]] == "built"] or [np.nan]) for bi in range(nb)]
        M[s] = res
    bl = [f"{lo}-{hi} s" for lo, hi in C.BLOCKS]
    print("\n== per source (mean over rides; n=%d; chance top1 = %.3f) ==" % (len(ids), 1 / len(ids)))
    for s in srcs:
        r = M[s]
        print(f"\n[{s}]")
        for bi, b in enumerate(bl):
            tv = 0.5 * np.abs(r["hist"][bi] - M["real"]["hist"][bi]).sum()
            m, lo, hi = C.boot_ci(r["ocm"][:, bi])
            print(f"  {b:8s} OCM {C.fmt(m, lo, hi)} | top1 {np.mean(r['rank'][:, bi] == 1):.2f} MRR {np.mean(1 / r['rank'][:, bi]):.3f}"
                  f" | FLIP {r['flip'][:, bi].mean():.3f} G2B {r['g2b'][bi]:.3f} B2G {r['b2g'][bi]:.3f} TV {tv:.3f}"
                  f" | hist " + " ".join(f"{g}:{p:.2f}" for g, p in zip(clip_T, r["hist"][bi]))
                  + f" | MOT {r['mot'][:, bi].mean():.4f} PMOT {r['pmot'][:, bi].mean():.2f}"
                  + f" | MR {C.fmt(*C.boot_ratio(r['mot'][:, bi], M['real']['mot'][:, bi]))}"
                  + f" | HUG {C.fmt(*C.boot_ci(r['own'][:, bi] - M['real']['own'][:, bi]))}")
    js = {"n": len(ids), "rides": ids, "clip": clip.kind, "seed_group": {i: clip_T[g_seed[i]] for i in ids},
          "per_source": {s: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in M[s].items()} for s in srcs},
          "compare": {}}
    print("\n== paired comparisons B minus A (ride bootstrap 95% CI) ==")
    for cmp in a.compare:
        A_, B_ = cmp.split(":")
        if A_ not in M or B_ not in M:
            print(f"  skip {cmp}")
            continue
        print(f"\n[{B_} minus {A_}]")
        js["compare"][cmp] = {}
        for bi, b in enumerate(bl):
            row = {}
            for k in ("ocm", "flip", "own"):
                row[k] = C.boot_ci(M[B_][k][:, bi] - M[A_][k][:, bi])
            row["mr_ratio"] = C.boot_ratio(M[B_]["mot"][:, bi], M[A_]["mot"][:, bi])
            sd_a = C.boot_ci(M[A_]["ocm"][:, bi])
            js["compare"][cmp][b] = row
            print(f"  {b:8s} dOCM {C.fmt(*row['ocm'])} | dFLIP {C.fmt(*row['flip'])} | dHUG {C.fmt(*row['own'])}"
                  f" | MOT ratio B/A {C.fmt(*row['mr_ratio'])}")
    if a.primary_block is not None:
        bi = a.primary_block
        print(f"\nPRIMARY block {bl[bi]} (pre-registered): see the dOCM rows above for this block.")
    json.dump(js, open(out / "summary.json", "w"), indent=1)
    print(f"\nwrote {out / 'summary.json'}")


def res_flipdir(E, s, i, bi, clip, nk, src_g, dst_g, names):
    gr = clip.group(E[(s, i)]["clip"][bi * nk:(bi + 1) * nk])
    return float((gr == names.index(dst_g)).float().mean())


if a.mode == "extract":
    extract()
else:
    summary()
