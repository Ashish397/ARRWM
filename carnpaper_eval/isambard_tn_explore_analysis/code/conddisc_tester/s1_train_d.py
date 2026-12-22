#!/usr/bin/env python3
"""Stage 1: D-only test of the conditional pixel-GAN discriminator on a FROZEN run-1d generator's rollouts.

  python s1_train_d.py OUT --variant cond_warm|uncond_warm|cond_fresh --init OUT/../s0/d_r1d_s600.pt
                       [--updates 1000] [--eval-at 0 50 100 200 500 1000]

D = model.pixel_gan.PixelGAN exactly as run 1d/1e builds it (common.PG_KW), loss = PixelGAN.d_loss (RpGAN + exact
R1/R2 gamma 3; conditional: own condition on real and fake + mismatched-context term weight 1.0), Adam lr 2e-4
betas (0, 0.9), no clipping -- the code under test, not a re-implementation. Data mimics the trainer's GAN step:
per "G step" 4 windows (4 ranks x batch 1), one chunk region each; 5 D updates on disjoint frame groups (2 stored frames
per window per update, 1 crop 240x416 each); partner context per window from a 256-entry FIFO of (v_ctx, ride, group),
different ride, any scene (as _pixel_gan_cond_context). Offsets = pixel frames after the seed end, log1p/log(256).
Variants: cond_warm   = run-1d D (stat + patch + optimizer state) + zero-init conditional term  (Stage-2 / resume setting)
          uncond_warm = run-1d D continued unconditionally on the same batches                    (control)
          cond_fresh  = all head params fresh (seed 0)                                            (run-1e from-scratch D)
Eval (val rides = ride-disjoint training-pool rides; evalset = 17 held-out eval rides, offsets to 60 s), every --eval-at:
  E1 cond_acc  = P[D(real|own ctx) > D(real|wrong ctx)], 4 cross-group + 4 within-group fixed partners per ride
  E2 acc_fixed = same with frozen cosine(pooled VGG relu4_3 of the frame, v_ctx) -- what a fixed feature already gives
  E3 Pref      = P[D(x_own|c_own) > D(x_other|c_own)], x_other = real frame of a cross-group ride at the same offset
                 (uncond: P[D(x_own) > D(x_other)] = the marginal scene preference the generator feels)
  E4 AUC_keep  = within-ride P[D(kept fake|c_own) > D(flipped fake|c_own)], kept/flipped = CLIP group of the fake frame
                 equal / not equal to the ride's seed group (majority CLIP group of the 4 ctx frames)
  E5 CP        = P[D(copy|c_own, off k) > D(real_k|c_own, off k)], copy = last real seed frame shown at offset k
  E6 realism   = P[D(real_k|c) > D(fake_k|c)], same ride and offset; mean D(real) - D(fake)
  E7 (final only) gradient: 10 normalised ascent steps on D(x|c_own) from green-ride val fakes; cos(Delta DINO, u_green)
                 with u_green = normalize(mu_green - mu_built) of centred DINO over val real frames; vs smooth random.
Offset blocks: training range 0-5 / 5-15 / 15-25.5 s (val), 0-15 / 15-30 / 30-45 / 45-60 s (evalset).
All per-ride quantities get ride-level bootstrap 95% CIs. Thresholds: TEST_PLAN.md Stage 1 (checked in s1_report.py).
"""
import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--variant", required=True, choices=["cond_warm", "uncond_warm", "cond_fresh"])
ap.add_argument("--init", required=True)
ap.add_argument("--updates", type=int, default=1000)
ap.add_argument("--eval-at", type=int, nargs="+", default=[0, 50, 100, 200, 500, 1000])
ap.add_argument("--mis-weight", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-train", type=int, default=0, help="debug: cap training rides")
a = ap.parse_args()
out = Path(a.out)
res_dir = out / "s1_results"
res_dir.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
COND = a.variant.startswith("cond")
torch.manual_seed(a.seed)
rng = random.Random(a.seed)
GI = {g: k for k, g in enumerate(C.GROUPS)}

# ---------------------------------------------------------------- data
rides = {"train": [], "val": [], "evalset": []}
for f in sorted(glob.glob(str(out / "frames" / "*.pt"))):
    d = torch.load(f, weights_only=False)
    rides.setdefault(d["split"], []).append(d)
if a.max_train:
    rides["train"] = rides["train"][:a.max_train]
print(f"[s1] rides: " + ", ".join(f"{k} {len(v)}" for k, v in rides.items()), flush=True)
for split in rides:
    for d in rides[split]:
        d["ref_g"] = int(torch.mode(d["clip_g"]["ctx"]).values)        # seed group by CLIP (frame content)

# ---------------------------------------------------------------- D
torch.manual_seed(a.seed)
pg = C.build_pg(dev, cond=COND)
opt = torch.optim.Adam(list(pg.head_parameters()), lr=C.GAN_LR, betas=C.GAN_BETAS)
if a.variant != "cond_fresh":
    st = torch.load(a.init, map_location="cpu", weights_only=False)
    if COND:
        C.load_d_state(pg, st["pixel_gan"], opt, st["pixel_gan_optimizer"])
    else:
        pg.load_state_dict(st["pixel_gan"], strict=True)
        opt.load_state_dict(st["pixel_gan_optimizer"])
pg.train()
print(f"[s1] variant {a.variant} head params {sum(p.numel() for p in pg.head_parameters()) / 1e6:.2f}M", flush=True)


@torch.no_grad()
def ctxvec_full(frames_u8):
    """pooled relu4_3 at 3 scales on FULL frames (the v_ctx feature space) -> [N, 1536]."""
    outv = []
    for i in range(0, len(frames_u8), 8):
        x = C.u8_to_pm1(frames_u8[i:i + 8], dev)
        with torch.autocast(device_type="cuda", enabled=False):
            outv.append(pg._ctx_vec(pg._feature_maps(x)).cpu())
    return torch.cat(outv)


for split in rides:
    for d in rides[split]:
        x = C.u8_to_pm1(d["ctx4"], dev)[None]
        d["v"] = pg.context_embedding(x)[0].cpu()                        # same call as the trainer
        if split != "train":
            d["vec_real"] = ctxvec_full(d["real"])

# ---------------------------------------------------------------- training
qv, qi, qg = [], [], []


def g_step(u):
    """One trainer-like GAN step: 4 windows, 5 D updates on disjoint frame pairs. Returns list of d_logs."""
    global qv, qi, qg
    tr = rides["train"]
    pick = rng.sample(range(len(tr)), 4)
    n = int(tr[0]["real"].shape[0])
    starts = [rng.randrange(0, n - 10 + 1) for _ in pick]
    perms = [rng.sample(range(10), 10) for _ in pick]
    # FIFO: this step's entries first (newest first), then partners (different ride, any scene)
    qv = [tr[i]["v"] for i in pick] + qv
    qi = [i for i in pick] + qi
    qg = [GI.get(tr[i]["group"], 4) for i in pick] + qg
    qv, qi, qg = qv[:256], qi[:256], qg[:256]
    wrong, same = [], []
    for i in pick:
        cand = [k for k in range(len(qi)) if qi[k] != i]
        j = cand[rng.randrange(len(cand))]
        wrong.append(qv[j])
        same.append(float(qg[j] == GI.get(tr[i]["group"], 4)))
    g = torch.Generator(device="cpu").manual_seed(1000003 * (u + 1) + 11)
    logs = []
    for grp in range(5):
        fi = [[s + p[2 * grp], s + p[2 * grp + 1]] for s, p in zip(starts, perms)]
        real = torch.stack([C.u8_to_pm1(tr[i]["real"][f_], dev) for i, f_ in zip(pick, fi)])     # [4,2,3,H,W]
        fake = torch.stack([C.u8_to_pm1(tr[i]["fake"][f_], dev) for i, f_ in zip(pick, fi)])
        opt.zero_grad(set_to_none=True)
        if COND:
            rc, fc, plan = pg.sample_crops(real, fake, g, return_plan=True)
            bi = [p_[0] for p_ in plan]
            offs = C.off_scale([int(tr[pick[b]]["off"][fi[b][f_]]) for b, f_, _, _ in plan]).to(dev)
            v_own = torch.stack([tr[pick[b]]["v"] for b in bi]).to(dev)
            v_w = torch.stack([wrong[b] for b in bi]).to(dev)
            sg = torch.tensor([same[b] for b in bi], device=dev)
            loss, lg = pg.d_loss(rc, fc, cond=(v_own, offs), cond_wrong=(v_w, offs), mis_weight=a.mis_weight,
                                 wrong_same_group=sg)
        else:
            rc, fc = pg.sample_crops(real, fake, g)
            loss, lg = pg.d_loss(rc, fc)
        loss.backward()
        opt.step()
        logs.append(lg)
    return logs


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def parts_of(frames_u8):
    bs, pls = [], []
    for i in range(0, len(frames_u8), 8):
        b, p = C.d_parts(pg, C.u8_to_pm1(frames_u8[i:i + 8], dev))
        bs.append(b.cpu())
        pls.append(None if p is None else [t.cpu() for t in p])
    base = torch.cat(bs)
    pooled = None if pls[0] is None else [torch.cat([p[k] for p in pls]) for k in range(len(pls[0]))]
    return base, pooled


def condl(pooled, v, offs):
    """cond term for frames with pooled features under v [N, Dc] / offsets (frames) [N]."""
    if pooled is None:
        return torch.zeros(len(offs))
    return C.cond_logit(pg, [p.to(dev) for p in pooled], v.to(dev), C.off_scale(offs).to(dev)).cpu()


def blocks_for(split):
    return [(0, 5), (5, 15), (15, 26)] if split == "val" else list(C.BLOCKS)


def evaluate(split, final=False):
    R = rides[split]
    if not R:
        return {}
    pg.eval()
    P = {}
    for k, d in enumerate(R):
        br, pr = parts_of(d["real"])
        bf, pf = parts_of(d["fake"])
        bc, pc = parts_of(d["ctx4"][-1:])
        P[k] = (br, pr, bf, pf, bc, pc)
    prng = random.Random(123)
    partners = {}
    for k, d in enumerate(R):
        cross = [j for j, e in enumerate(R) if j != k and e["group"] != d["group"]]
        within = [j for j, e in enumerate(R) if j != k and e["group"] == d["group"]]
        partners[k] = (prng.sample(cross, min(4, len(cross))), prng.sample(within, min(4, len(within))))
    blocks = blocks_for(split)
    per = {key: {} for key in ("acc_cross", "acc_within", "fix_cross", "fix_within", "pref", "cp", "real_gt_fake",
                                "dgap", "auc_keep", "auc_keep_margin")}
    for k, d in enumerate(R):
        br, pr, bf, pf, bc, pc = P[k]
        off = d["off"].float()
        n = len(off)
        v_own = d["v"][None].expand(n, -1)
        own_r = br + condl(pr, v_own, off)
        own_f = bf + condl(pf, v_own, off)
        cross, within = partners[k]
        tsec = (off + 1) / C.FPS
        bidx = torch.tensor([next((b for b, (lo, hi) in enumerate(blocks) if lo < t <= hi), len(blocks) - 1)
                             for t in tsec.tolist()])
        vr = d.get("vec_real")
        for name, js, fixname in (("acc_cross", cross, "fix_cross"), ("acc_within", within, "fix_within")):
            if not js:
                continue
            accs, fixs = [], []
            for j in js:
                if COND:
                    co, cw = condl(pr, v_own, off), condl(pr, R[j]["v"][None].expand(n, -1), off)
                    accs.append((co > cw).float() + 0.5 * (co == cw).float())          # ties (zero-init P) = 0.5
                cos_o = F.cosine_similarity(vr, d["v"][None], dim=1)
                cos_w = F.cosine_similarity(vr, R[j]["v"][None], dim=1)
                fixs.append((cos_o > cos_w).float())
            for b in range(len(blocks)):
                m = bidx == b
                if m.any():
                    if COND:
                        per[name].setdefault(b, []).append(float(torch.stack(accs)[:, m].mean()))
                    per[fixname].setdefault(b, []).append(float(torch.stack(fixs)[:, m].mean()))
        # E3 preference: own real frame vs cross-group partner's real frame at the same stored index, own condition
        if cross:
            pv = []
            for j in cross:
                bj, pj = P[j][0], P[j][1]
                other = bj + condl(pj, v_own, off)
                pv.append((own_r > other).float())
            pv = torch.stack(pv)
            per["pref"].setdefault("all", []).append((d["group"], float(pv.mean())))
            for b in range(len(blocks)):
                m = bidx == b
                if m.any():
                    per["pref"].setdefault(b, []).append((d["group"], float(pv[:, m].mean())))
        # E5 copy preference, E6 realism
        cp_l = bc.expand(n) + condl([p.expand(n, -1) for p in pc] if pc is not None else None, v_own, off)
        for b in range(len(blocks)):
            m = bidx == b
            if m.any():
                per["cp"].setdefault(b, []).append(float((cp_l[m] > own_r[m]).float().mean()
                                                         + 0.5 * (cp_l[m] == own_r[m]).float().mean()))
                per["real_gt_fake"].setdefault(b, []).append(float((own_r[m] > own_f[m]).float().mean()))
                per["dgap"].setdefault(b, []).append(float((own_r[m] - own_f[m]).mean()))
        # E4 kept vs flipped fakes (within ride)
        gf = d["clip_g"]["fake"]
        kept, flip = gf == d["ref_g"], gf != d["ref_g"]
        if kept.any() and flip.any():
            x, y = own_f[kept][:, None], own_f[flip][None, :]
            per["auc_keep"].setdefault("all", []).append(float((x > y).float().mean() + 0.5 * (x == y).float().mean()))
            if COND and cross + within:
                mw = torch.stack([condl(pf, R[j]["v"][None].expand(n, -1), off) for j in cross + within]).mean(0)
                mg = condl(pf, v_own, off) - mw
                x, y = mg[kept][:, None], mg[flip][None, :]
                per["auc_keep_margin"].setdefault("all", []).append(float((x > y).float().mean() + 0.5 * (x == y).float().mean()))
    resd = {}
    for key, dd in per.items():
        resd[key] = {}
        for b, vals in dd.items():
            if key == "pref":
                bykey = {}
                for g_, v_ in vals:
                    bykey.setdefault(g_, []).append(v_)
                bykey["all"] = [v_ for _, v_ in vals]
                resd[key][str(b)] = {g_: C.boot_ci(v_) + (len(v_),) for g_, v_ in bykey.items()}
            else:
                resd[key][str(b)] = C.boot_ci(vals) + (len(vals),)
        resd["blocks"] = [f"{lo}-{hi} s" for lo, hi in blocks]
    resd["rides"] = [d["cid"] for d in R]
    resd["groups"] = [d["group"] for d in R]
    resd["raw"] = {key: {str(b): vals for b, vals in dd.items()} for key, dd in per.items()}
    if final and split == "val":
        resd["grad"] = grad_test(R, P)
    pg.train()
    return resd


def grad_test(R, P):
    """E7: ascent on D(x|c_own) (uncond: D(x)) from green-ride val fakes; DINO-space direction vs u_green."""
    dino = C.Dino(dev)
    reals = torch.cat([d["dino"]["real"] for d in R])
    greal = torch.cat([d["clip_g"]["real"] for d in R])
    mu = reals.mean(0)
    z = F.normalize(reals - mu, dim=-1)
    u = F.normalize(z[greal == GI["green"]].mean(0) - z[greal == GI["built"]].mean(0), dim=0)
    out_g, out_r = {}, {}
    for k, d in enumerate(R):
        if d["ref_g"] != GI["green"]:
            continue
        idx = np.linspace(0, len(d["off"]) - 1, 4).astype(int)
        for t in idx:
            x0 = C.u8_to_pm1(d["fake"][t:t + 1], dev)
            off = d["off"][t:t + 1]
            gen = torch.Generator().manual_seed(int(1000 * k + t))
            rd = F.avg_pool2d(torch.randn(x0.shape, generator=gen), 17, stride=1, padding=8).to(dev)
            rd = rd / rd.pow(2).mean().sqrt()
            for mode in ("grad", "rand"):
                x = x0.clone()
                for _ in range(10):
                    if mode == "grad":
                        xg = x.detach().requires_grad_(True)
                        b, p = C.d_parts(pg, xg, need_grad=True)
                        if p is not None:
                            b = b + pg.head.cond_logit(p, pg.head.cond_code(d["v"][None].to(dev), C.off_scale(off).to(dev))).view(-1)
                        (gr,) = torch.autograd.grad(b.sum(), xg)
                        dd = gr / gr.pow(2).mean().sqrt().clamp_min(1e-12)
                    else:
                        dd = rd
                    x = (x + (4.0 / 255.0) * dd).clamp(-1, 1)
                f = dino(torch.cat([x0, x]))
                cs = float(F.cosine_similarity(f[1] - f[0], u, dim=0))
                (out_g if mode == "grad" else out_r).setdefault(d["cid"], []).append(cs)
    gm = [np.mean(v) for v in out_g.values()]
    rm = [np.mean(out_r[k]) for k in out_g]
    return {"grad": C.boot_ci(gm) + (len(gm),), "rand": C.boot_ci(rm) + (len(rm),),
            "diff": C.boot_ci(np.array(gm) - np.array(rm)) + (len(gm),)}


# ---------------------------------------------------------------- main loop
hist = []
results = {"variant": a.variant, "init": a.init, "evals": {}}
n_g = a.updates // 5
t0 = time.time()
for u in range(n_g + 1):
    upd = 5 * u
    if upd in a.eval_at:
        final = upd == max(a.eval_at)
        results["evals"][upd] = {s: evaluate(s, final=final) for s in ("val", "evalset")}
        json.dump(results, open(res_dir / f"{a.variant}.json", "w"), indent=1)
        ev = results["evals"][upd]["val"]
        msg = f"[s1] {a.variant} upd {upd}"
        if COND and "acc_cross" in ev:
            msg += " acc_cross " + " ".join(f"{v[0]:.3f}" for v in ev["acc_cross"].values())
        msg += " | fix_cross " + " ".join(f"{v[0]:.3f}" for v in ev["fix_cross"].values())
        msg += " | pref " + " ".join(f"{g_}:{v_[0]:.3f}" for g_, v_ in ev["pref"].get("all", {}).items())
        msg += " | cp " + " ".join(f"{v[0]:.3f}" for v in ev["cp"].values())
        print(msg + f" ({time.time() - t0:.0f}s)", flush=True)
    if u == n_g:
        break
    logs = g_step(u)
    keys = [k for k in logs[0] if isinstance(logs[0][k], (int, float))]
    hist.append({k: float(np.mean([lg[k] for lg in logs])) for k in keys})
    if (u + 1) % 5 == 0:
        h = hist[-1]
        print(f"[s1] {a.variant} upd {5 * (u + 1)} " + " ".join(f"{k}={h[k]:.4f}" for k in
              ("d_real", "d_fake", "r1", "r2", "cond_mis", "cond_acc", "cond_abs", "uncond_abs", "ctx_hug_gap") if k in h),
              flush=True)
results["train_hist"] = hist
json.dump(results, open(res_dir / f"{a.variant}.json", "w"), indent=1)
print(f"[s1] {a.variant} done ({time.time() - t0:.0f}s)", flush=True)
