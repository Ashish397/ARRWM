#!/usr/bin/env python3
"""Stage 0c (Dec-14, user: "run your earlier GAN gradient test on CARN"): does CARN's training-time commit operation push
content toward built-up scenes (or toward the data mix)?

What run 1d actually does with CARN (ADP_R1d3_dec13_j9374431.log): reverse_noiser_correction_source=f_forward,
carn_fnoise_prob=0.5, alpha0 1, 1 step, carn_fg_mode=aligned (no low-pass), absolute level = chunk index - 2 (cap 16), F
called at level + forward_noiser_rollout2_seed_gap (2). So on half the rides every COMMITTED chunk (the AR memory) is
replaced by x + F(x, level+2) during training ([CARN-FREL] ~0.2 relative change). G never touches the generator.
Test (same recipe as the D test, Stage 0a): for latent chunks x, apply exactly that operation with run 1d's F and measure
the direction of the change in independent feature spaces:
  * DINOv2-L CLS: cos(f(x+dF) - f(x), u), u = normalize(mu_built - mu_green) over the REAL base frames (caption groups);
  * CLIP ViT-H-14 zero-shot: change in P(built) and P(green) (softmax over the 4 groups, logit scale 100).
Control: a smooth random latent perturbation with the same per-sample norm as F's change (Gaussian, 3x3 latent box blur).
Also F applied 4 times (amplified probe) and the moment-preserving variant (in case preserve_moments was live).
Samples: REAL chunks from training-pool rides (16 green / 16 residential / 16 built, same pool rule as Stage 0a) at levels
2/6/10/14, and FAKE chunks of run 1d s1000 rollouts (out/long/es_r1d_s1000) at generated chunks 4/10/20/30 with their own
training level. Decoding: decode_video with the 6 true preceding latents (real) / 6 preceding stream latents (fake).
   python s0_carn.py run OUT --ckpt CKPT [--fake-tag es_r1d_s1000]     then  python s0_carn.py summary OUT
"""
import argparse, json, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["run", "summary"]); ap.add_argument("out")
ap.add_argument("--ckpt", default=None); ap.add_argument("--fake-tag", default="es_r1d_s1000")
ap.add_argument("--name", default="r1d_s1000")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
dev = "cuda"
GAP, MAXL = 2, 16


def load_F(ck):
    from model.forward_noiser import ForwardNoiser
    raw = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)
    sd = {k.replace("_fsdp_wrapped_module.", "").replace("module.", ""): v for k, v in raw["forward_noiser"].items()}
    nb = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    ms = next((int(v.shape[0]) - 1 for k, v in sd.items() if k.endswith("emb.weight") and v.dim() == 2), 16)
    fn = ForwardNoiser(latent_channels=int(sd["out_proj.weight"].shape[0]), hidden_dim=int(sd["out_proj.weight"].shape[1]),
                       num_blocks=nb, max_carn_step=ms)
    fn.load_state_dict(sd, strict=True)
    print(f"[carn] F loaded: blocks {nb} max_carn_step {ms}", flush=True)
    return fn.to(dev, torch.bfloat16).eval().requires_grad_(False)


@torch.no_grad()
def f_delta(fn, x, lvl):  # x [3,16,h,w] float -> delta, as _dedrift_with_reverse_noiser f_forward (alpha 1, 1 step)
    d = fn(x[None].to(dev, torch.bfloat16), torch.tensor([lvl + GAP], device=dev), residual=False).float()[0]
    return d.cpu()


def preserve(z, cur):  # reverse_noiser_preserve_moments block, per sample
    dims = [0, 2, 3]
    mi, mo = z.mean(dim=dims, keepdim=True), cur.mean(dim=dims, keepdim=True)
    di, do = z - mi, cur - mo
    return do * (di.abs().mean() / (do.abs().mean() + 1e-6)) + mi


def rand_like_norm(d, seed):
    g = torch.Generator().manual_seed(seed)
    n = torch.randn(d.shape, generator=g)
    n = F.avg_pool2d(n.reshape(-1, *n.shape[-2:])[:, None], 3, stride=1, padding=1)[:, 0].reshape(d.shape)
    return n * (d.norm() / n.norm())


def run():
    import zarr
    fn = load_F(a.ckpt)
    vae, clip, dino = C.load_vae(dev), C.Clip(dev), C.Dino(dev)
    lab = json.load(open(C.SCENE_LABELS))["labels"]
    hold = {l.strip() for l in open(C.HOLDOUT) if l.strip() and not l.startswith("#")}
    pool = {}
    for z, s in lab.items():
        if z not in hold and s not in ("night", "unknown") and C.GROUP[s] in ("green", "residential", "built"):
            pool.setdefault(C.GROUP[s], []).append(z)
    rng = random.Random(0)
    samples = []   # (kind, ride, cap_group, x[3,16,h,w], ctx[6,16,h,w], level)
    for g in ("green", "residential", "built"):
        zs = sorted(pool[g]); rng.shuffle(zs); got = 0
        for z in zs:
            if got >= 16:
                break
            n_eff = int(zarr.open_group(str(C.ENC / z), mode="r")["latents"].shape[0]) - 1
            if n_eff < 60:
                continue
            off = 3 * rng.randrange(3, (n_eff - 8) // 3)
            x, ctx = C.zlat(z, off, off + 3), C.zlat(z, off - 6, off)
            for lvl in (2, 6, 10, 14):
                samples.append(("real", z, g, x, ctx, lvl))
            got += 1
    for r in C.eval_rows(with_future=False):
        p = C.A / "out/long" / a.fake_tag / f"{r['context_id']}_RANDSEG_s0_long.pt"
        if not p.exists():
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        seed = torch.load(r["bundle"], map_location="cpu", weights_only=False)["seed"].float()
        seed = seed.reshape(-1, *seed.shape[-3:])
        st = torch.cat([seed, d["committed"].float().reshape(-1, *seed.shape[-3:])])
        for k in (4, 10, 20, 30):
            c = 3 + k; s0 = 3 * c
            if s0 + 3 > len(st):
                continue
            samples.append((f"fake:{a.fake_tag}", r["context_id"], C.GROUP.get(r["scene"], "?"), st[s0:s0 + 3], st[s0 - 6:s0],
                            min(max(0, c - 2), MAXL)))
    print(f"[carn] samples {len(samples)}", flush=True)
    rows = []
    VAR = ("base", "F", "Fpres", "F4", "rand")
    for i, (kind, ride, g, x, ctx, lvl) in enumerate(samples):
        d = f_delta(fn, x, lvl)
        x4 = x.clone()
        for _ in range(4):
            x4 = x4 + f_delta(fn, x4, lvl)
        vs = {"base": x, "F": x + d, "Fpres": preserve(x, x + d), "F4": x4, "rand": x + rand_like_norm(d, 1000 + i)}
        rec = {"kind": kind, "ride": ride, "cap_group": g, "level": lvl, "rel": float(d.norm() / x.norm())}
        for v in VAR:
            fr = C.decode_stream(vae, vs[v], ctx, dev)
            xs = C.u8_to_pm1(fr[[2, 6, 10]], dev)
            rec[f"dino_{v}"] = dino(xs).mean(0).cpu()
            rec[f"clip_{v}"] = clip.embed(xs).mean(0).cpu()
        rows.append(rec)
        if i % 20 == 0:
            print(f"[carn] {i}/{len(samples)} {kind} {g} lvl {lvl} rel {rec['rel']:.3f}", flush=True)
    torch.save({"rows": rows, "T": clip.T.cpu(), "ckpt": a.ckpt, "name": a.name}, out / f"carn_{a.name}.pt")
    print("[carn] run done", flush=True)


def summary():
    for f in sorted(out.glob("carn_*.pt")):
        D = torch.load(f, weights_only=False); rows, T = D["rows"], D["T"]
        print(f"\n== CARN commit operation (F, f_forward) of {D['name']}  ({D['ckpt']})")
        real = [r for r in rows if r["kind"] == "real"]
        mb = torch.stack([r["dino_base"] for r in real if r["cap_group"] == "built"]).mean(0)
        mg = torch.stack([r["dino_base"] for r in real if r["cap_group"] == "green"]).mean(0)
        u = F.normalize(mb - mg, dim=0)

        def pgrp(e):
            return torch.softmax(100 * F.normalize(e, dim=0) @ T.T, -1)
        print(f"  F relative size |dF|/|x|: real {np.mean([r['rel'] for r in real]):.3f} | fake "
              f"{np.mean([r['rel'] for r in rows if r['kind'] != 'real'] or [np.nan]):.3f}  (training [CARN-FREL] ~0.2)")
        for kind in sorted({r["kind"] for r in rows}):
            for g in ("green", "residential", "built"):
                R = [r for r in rows if r["kind"] == kind and r["cap_group"] == g]
                if not R:
                    continue
                rides = sorted({r["ride"] for r in R})
                line = f"  {kind:20s} start {g:11s} (rides {len(rides)}, chunks {len(R)})"
                for v in ("F", "Fpres", "F4", "rand"):
                    # per ride mean, then ride bootstrap
                    cs = [np.mean([float(F.cosine_similarity(r[f'dino_{v}'] - r['dino_base'], u, dim=0)) for r in R if r["ride"] == k]) for k in rides]
                    db = [np.mean([float(pgrp(r[f'clip_{v}'])[2] - pgrp(r['clip_base'])[2]) for r in R if r["ride"] == k]) for k in rides]
                    line += f"\n      {v:5s}: DINO cos(change, built-green) {C.fmt(*C.boot_ci(cs))} | CLIP dP(built) {C.fmt(*C.boot_ci(db))}"
                print(line)
        # F minus random, paired per chunk, all starts pooled per kind
        for kind in sorted({r["kind"] for r in rows}):
            R = [r for r in rows if r["kind"] == kind]
            rides = sorted({r["ride"] for r in R})
            dd = [np.mean([float(F.cosine_similarity(r['dino_F'] - r['dino_base'], u, dim=0) - F.cosine_similarity(r['dino_rand'] - r['dino_base'], u, dim=0)) for r in R if r["ride"] == k]) for k in rides]
            dp = [np.mean([float(pgrp(r['clip_F'])[2] - pgrp(r['clip_rand'])[2]) for r in R if r["ride"] == k]) for k in rides]
            print(f"  {kind:20s} ALL starts, F minus random: DINO cos {C.fmt(*C.boot_ci(dd))} | CLIP dP(built) {C.fmt(*C.boot_ci(dp))} (rides {len(rides)})")


if __name__ == "__main__":
    run() if a.mode == "run" else summary()
