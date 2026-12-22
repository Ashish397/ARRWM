#!/usr/bin/env python3
"""Stage 0a: does the UNCONDITIONAL pixel-GAN D of run 1d pull frames toward built-up scenes (and run 1's toward parks)?

  prep:     python s0_hyp_d.py prep OUT [--steps 400 600 1000]          (GPU 0; extracts D states, decodes frames)
  score:    python s0_hyp_d.py score OUT --d NAME                        (one D per GPU; NAME in d_names())
  summary:  python s0_hyp_d.py summary OUT

D states: run 1d full checkpoints (pixel_gan + pixel_gan_optimizer extracted to OUT/d_r1d_sSTEP.pt, reused by Stage 1/2)
and run 1's step-800 D (analysis/out/judge_r4/d_run1_vgg.pt, extracted earlier; old weunz data, parks attractor).
Frames (never shown except the ascent sheet, which uses only face-reviewed eval SEED frames):
  * REAL training-pool frames: 16 rides per caption group green / residential / built (+ 8 indoor), not held out, not
    night/unknown, random chunk-aligned window (rng seed 0); 4 frames per ride from 4 latents decoded with decode_video and
    the 6 true preceding latents. Each frame also gets a CLIP group (frame-level label; analysis uses the frame label).
  * FAKE frames: es_r1d_s600 and es_r1_s800 eval rollouts, 8 frames in 0-25 s (inside the training rollout depth, cap 34
    chunks = 25.5 s), decoded as one stream with true context.
Measures (per D; logits = mean over the 5 fixed 240x416 crops, the trained crop size):
  L1  mean D(real) per frame-CLIP group, ride-level bootstrap CI;  AUC_bg = P[D(real built) > D(real green)] over frame
      pairs, CI by resampling rides within each group.
  L2  same on FAKE frames grouped by the frame's CLIP group.
  G1  gradient direction: x_K = 10 steps of normalised-gradient ASCENT on D (each step RMS 2/255 per pixel, the
      direction G's GAN loss moves a fake), from green-group frames (real and fake). cos(Delta f, u) with
      u = normalize(mu_built - mu_green) of centred features over the real frames, f = DINOv2-L CLS (independent net) and
      f = pooled VGG relu4_3 (D's own trunk). Control: the same 10 steps along a fixed smooth random direction
      (Gaussian noise blurred with a 17 px box, same RMS). Reported per D: mean cos(+grad), mean cos(random),
      paired difference with ride-level bootstrap CI.
Pre-registered reading (TEST_PLAN.md Stage 0a): see the plan; this script only computes.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["prep", "score", "summary"])
ap.add_argument("out")
ap.add_argument("--steps", type=int, nargs="+", default=[400, 600, 1000])
ap.add_argument("--d", default=None)
ap.add_argument("--fake-tags", nargs="+", default=["es_r1d_s600", "es_r1_s800"])
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
dev = "cuda"


def d_names():
    return ["r1_s800"] + [f"r1d_s{s}" for s in a.steps]


def d_path(name):
    return C.R1_D800_EXTRACTED if name == "r1_s800" else out / f"d_{name}.pt"


def training_pool():
    import zarr
    lab = json.load(open(C.SCENE_LABELS))["labels"]
    hold = {l.strip() for l in open(C.HOLDOUT) if l.strip() and not l.startswith("#")}
    pool = {}
    for z, s in lab.items():
        if z in hold or s in ("night", "unknown"):
            continue
        pool.setdefault(C.GROUP[s], []).append(z)
    return pool


def prep():
    for s in a.steps:
        f = out / f"d_r1d_s{s}.pt"
        if not f.exists():
            ck = torch.load(str(C.R1D_CKPT[s]), map_location="cpu", mmap=True, weights_only=False)
            torch.save({"pixel_gan": {k: v.clone() for k, v in ck["pixel_gan"].items()},
                        "pixel_gan_optimizer": ck["pixel_gan_optimizer"], "step": s, "src": str(C.R1D_CKPT[s])}, f)
            del ck
            print(f"[hyp] extracted D at run-1d step {s}", flush=True)
    import zarr
    vae, clip, dino = C.load_vae(dev), C.Clip(dev), C.Dino(dev)
    rng = random.Random(0)
    pool = training_pool()
    want = {"green": 16, "residential": 16, "built": 16, "indoor": 8}
    frames, meta = [], []
    for g, n in want.items():
        zs = sorted(pool.get(g, []))
        rng.shuffle(zs)
        got = 0
        for z in zs:
            if got >= n:
                break
            n_eff = int(zarr.open_group(str(C.ENC / z), mode="r")["latents"].shape[0]) - 1
            if n_eff < 60:
                continue
            off = 3 * rng.randrange(3, (n_eff - 8) // 3)
            try:
                fr = C.decode_stream(vae, C.zlat(z, off, off + 4), C.zlat(z, off - 6, off), dev)
            except Exception as e:  # noqa: BLE001
                print(f"[hyp] skip {z}: {e!r}", flush=True)
                continue
            for k in (2, 6, 10, 14):
                frames.append(fr[k])
                meta.append({"kind": "real", "ride": z, "cap_group": g, "off": off})
            got += 1
        print(f"[hyp] real {g}: {got} rides", flush=True)
    rows = C.eval_rows(with_future=False)
    for tag in a.fake_tags:
        for r in rows:
            p = C.A / "out/long" / tag / f"{r['context_id']}_RANDSEG_s0_long.pt"
            if not p.exists():
                print(f"[hyp] missing {p}", flush=True)
                continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            seed = torch.load(r["bundle"], map_location="cpu", weights_only=False)["seed"].float()
            seed = seed.reshape(-1, *seed.shape[-3:])
            com = d["committed"].float().reshape(-1, *seed.shape[-3:])[:102]          # first 25.5 s
            off = int(r["offset"])
            fr = C.decode_stream(vae, torch.cat([seed, com]), C.zlat(r["zarr"], off - 6, off), dev)[36:]
            for j in np.linspace(8, len(fr) - 1, 8).astype(int):
                frames.append(fr[j])
                meta.append({"kind": f"fake:{tag}", "ride": r["context_id"], "cap_group": C.GROUP.get(r["scene"], "?"),
                             "t": float((j + 1) / C.FPS)})
    # face-reviewed eval SEED frames of green rides (the only frames that may be shown: ascent sheet)
    for r in rows:
        if C.GROUP.get(r["scene"]) != "green":
            continue
        off = int(r["offset"])
        fr = C.decode_stream(vae, C.zlat(r["zarr"], off, off + 9), C.zlat(r["zarr"], off - 6, off), dev)
        frames.append(fr[20])
        meta.append({"kind": "evalseed", "ride": r["context_id"], "cap_group": "green"})
    X = np.stack(frames)
    xs = torch.from_numpy(X)
    emb_c, emb_d = [], []
    for i in range(0, len(xs), 32):
        x = C.u8_to_pm1(xs[i:i + 32], dev)
        emb_c.append(clip.embed(x).cpu())
        emb_d.append(dino(x).cpu())
    emb_c, emb_d = torch.cat(emb_c), torch.cat(emb_d)
    grp = clip.group(emb_c)
    for m, gi in zip(meta, grp.tolist()):
        m["clip_group"] = C.GROUPS[gi]
    torch.save({"frames": xs, "meta": meta, "clip": emb_c, "dino": emb_d, "clip_kind": clip.kind}, out / "hyp_frames.pt")
    print(f"[hyp] prep done: {len(meta)} frames", flush=True)


def smooth_dir(shape, seed):
    g = torch.Generator().manual_seed(seed)
    n = torch.randn(shape, generator=g)
    n = F.avg_pool2d(n, 17, stride=1, padding=8)
    return n


def score():
    name = a.d
    D = torch.load(out / "hyp_frames.pt", weights_only=False)
    pg = C.build_pg(dev, cond=False)
    sd = torch.load(d_path(name), map_location="cpu", weights_only=False)
    sd = sd.get("pixel_gan", sd)
    pg.load_state_dict(sd, strict=True)
    pg.eval()
    dino = C.Dino(dev)
    xs, meta = D["frames"], D["meta"]
    base = []
    for i in range(0, len(xs), 8):
        b, _ = C.d_parts(pg, C.u8_to_pm1(xs[i:i + 8], dev))
        base.append(b.cpu())
    base = torch.cat(base)
    # gradient-ascent direction test on green-group frames (real + fake), VGG-space and DINO-space feature change
    sel = [k for k, m in enumerate(meta) if m["clip_group"] == "green" and m["kind"] != "evalseed"]
    res = []
    for k in sel:
        x0 = C.u8_to_pm1(xs[k:k + 1], dev)
        rd = smooth_dir(x0.shape, 1000 + k).to(dev)
        rd = rd / rd.pow(2).mean().sqrt()
        outk = {"k": k}
        for mode in ("grad", "rand"):
            x = x0.clone()
            for _ in range(10):
                if mode == "grad":
                    xg = x.detach().requires_grad_(True)
                    b, _ = C.d_parts(pg, xg, need_grad=True)
                    (g,) = torch.autograd.grad(b.sum(), xg)
                    d = g / g.pow(2).mean().sqrt().clamp_min(1e-12)
                else:
                    d = rd
                x = (x + (2.0 / 255.0) * 2.0 * d).clamp(-1, 1)      # RMS 2/255 of the [0,1] range per step
            with torch.no_grad():
                fd = dino(torch.cat([x0, x]))
                fv = pg._ctx_vec(pg._feature_maps(torch.cat([x0, x])))
            outk[f"{mode}_dino"] = (fd[1] - fd[0]).cpu()
            outk[f"{mode}_vgg"] = (fv[1] - fv[0]).cpu()
        res.append(outk)
    # ascent sheet frames (face-reviewed eval seeds), 50 steps
    sheet = []
    for k in [k for k, m in enumerate(meta) if m["kind"] == "evalseed"]:
        x = C.u8_to_pm1(xs[k:k + 1], dev)
        for _ in range(50):
            xg = x.detach().requires_grad_(True)
            b, _ = C.d_parts(pg, xg, need_grad=True)
            (g,) = torch.autograd.grad(b.sum(), xg)
            x = (x + (4.0 / 255.0) * g / g.pow(2).mean().sqrt().clamp_min(1e-12)).clamp(-1, 1)
        sheet.append(((x[0].detach().float() + 1) * 127.5).round().byte().permute(1, 2, 0).cpu())
    # real-frame feature means for u (VGG space; needs the trunk, any D has the same frozen VGG)
    vg = []
    with torch.no_grad():
        for i in range(0, len(xs), 8):
            vg.append(pg._ctx_vec(pg._feature_maps(C.u8_to_pm1(xs[i:i + 8], dev))).cpu())
    torch.save({"base": base, "grad": res, "sheet": sheet, "vgg": torch.cat(vg)}, out / f"hyp_score_{name}.pt")
    print(f"[hyp] scored {name}", flush=True)


def summary():
    D = torch.load(out / "hyp_frames.pt", weights_only=False)
    meta = D["meta"]
    real = [k for k, m in enumerate(meta) if m["kind"] == "real"]
    print(f"frames: {len(meta)}; clip: {D['clip_kind']}")
    cap_vs_clip = {}
    for k in real:
        cap_vs_clip.setdefault(meta[k]["cap_group"], []).append(meta[k]["clip_group"])
    for g, v in cap_vs_clip.items():
        print(f"  caption {g:12s} -> CLIP frame groups " + " ".join(f"{x}:{v.count(x)}" for x in C.GROUPS))

    def ufrom(feat):
        mu = feat[real].mean(0)
        z = F.normalize(feat - mu, dim=-1)
        mg = z[[k for k in real if meta[k]["clip_group"] == "green"]].mean(0)
        mb = z[[k for k in real if meta[k]["clip_group"] == "built"]].mean(0)
        return F.normalize(mb - mg, dim=0)

    u_d = ufrom(D["dino"])
    rep = {}
    for name in d_names():
        f = out / f"hyp_score_{name}.pt"
        if not f.exists():
            print(f"[{name}] not scored")
            continue
        S = torch.load(f, weights_only=False)
        base = S["base"].numpy()
        u_v = ufrom(S["vgg"])
        print(f"\n== D {name} ==")
        for kind in ["real"] + [f"fake:{t}" for t in a.fake_tags]:
            ks = [k for k, m in enumerate(meta) if m["kind"] == kind]
            line = []
            for g in C.GROUPS:
                kk = [k for k in ks if meta[k]["clip_group"] == g]
                if not kk:
                    continue
                per_ride = {}
                for k in kk:
                    per_ride.setdefault(meta[k]["ride"], []).append(base[k])
                m, lo, hi = C.boot_ci([np.mean(v) for v in per_ride.values()])
                line.append(f"{g} {m:+.3f} [{lo:+.3f},{hi:+.3f}] (rides {len(per_ride)}, frames {len(kk)})")
            print(f"  mean D on {kind:18s}: " + " | ".join(line))
            # AUC built > green, ride-level bootstrap within groups
            gk = {g: {} for g in ("green", "built")}
            for k in ks:
                if meta[k]["clip_group"] in gk:
                    gk[meta[k]["clip_group"]].setdefault(meta[k]["ride"], []).append(base[k])
            if gk["green"] and gk["built"]:
                def auc(gr, bu):
                    x = np.concatenate(gr)[:, None]
                    y = np.concatenate(bu)[None, :]
                    return float((y > x).mean() + 0.5 * (y == x).mean())
                G_, B_ = list(gk["green"].values()), list(gk["built"].values())
                rng = np.random.default_rng(0)
                bs = [auc([G_[i] for i in rng.integers(0, len(G_), len(G_))], [B_[i] for i in rng.integers(0, len(B_), len(B_))])
                      for _ in range(2000)]
                v = auc(G_, B_)
                rep.setdefault(name, {})[f"auc_bg_{kind}"] = (v, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
                print(f"    AUC_bg = P[D(built) > D(green)] on {kind}: {v:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
        for space, u in (("DINO", u_d), ("VGG", u_v)):
            for kind in ["real"] + [f"fake:{t}" for t in a.fake_tags]:
                rows_ = [r for r in S["grad"] if meta[r["k"]]["kind"] == kind]
                if not rows_:
                    continue
                key = "dino" if space == "DINO" else "vgg"
                cg = {}
                cr = {}
                for r in rows_:
                    ride = meta[r["k"]]["ride"]
                    cg.setdefault(ride, []).append(float(F.cosine_similarity(r[f"grad_{key}"], u, dim=0)))
                    cr.setdefault(ride, []).append(float(F.cosine_similarity(r[f"rand_{key}"], u, dim=0)))
                g_ = [np.mean(v) for v in cg.values()]
                r_ = [np.mean(cr[k]) for k in cg]
                dm = C.boot_ci(np.array(g_) - np.array(r_))
                rep.setdefault(name, {})[f"grad_{space}_{kind}"] = {"grad": C.boot_ci(g_), "rand": C.boot_ci(r_), "diff": dm}
                print(f"  ascent on green {kind:18s} frames, {space:4s}: cos(dF, built-green) grad {C.fmt(*C.boot_ci(g_))}"
                      f" | random {C.fmt(*C.boot_ci(r_))} | grad-random {C.fmt(*dm)} (rides {len(g_)})")
    json.dump(rep, open(out / "hyp_summary.json", "w"), indent=1)
    # ascent sheet (FACE REVIEW before showing): rows = D, columns = green eval seeds
    try:
        import cv2
        rows_img = []
        ks = [k for k, m in enumerate(meta) if m["kind"] == "evalseed"]
        orig = [D["frames"][k].numpy() for k in ks]
        rows_img.append(np.concatenate([cv2.resize(o, (416, 240)) for o in orig], 1))
        for name in d_names():
            f = out / f"hyp_score_{name}.pt"
            if f.exists():
                sh = torch.load(f, weights_only=False)["sheet"]
                im = np.concatenate([cv2.resize(s.numpy(), (416, 240)) for s in sh], 1)
                cv2.putText(im, f"D {name}: 50 ascent steps", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                rows_img.append(im)
        cv2.imwrite(str(out / "hyp_ascent_FACE_REVIEW_BEFORE_SHOWING.jpg"),
                    cv2.cvtColor(np.concatenate(rows_img, 0), cv2.COLOR_RGB2BGR))
    except Exception as e:  # noqa: BLE001
        print(f"sheet failed: {e!r}")


{"prep": prep, "score": score, "summary": summary}[a.mode]()
