#!/usr/bin/env python3
"""Stage 1 data: decode real futures and frozen-G rollouts into D-training frames (loss-path decode, as the trainer).

  python s1_decode.py OUT --index IDX --long-dir DIR --shard i --nshard 4 [--every 4] [--n-lat 102] [--split-name S]

Per ride (index row) it writes OUT/frames/<cid>.pt with uint8 frames [N, 480, 832, 3]:
  real   : true future latent (seed end + l) decoded with its 6 TRUE preceding latents (decode_chunk_with_context, K=6)
  fake   : the frozen generator's committed latent l decoded with ITS OWN 6 preceding latents (seed latents for l < 6),
           exactly the trainer's GAN decode (real: GT context; fake: student's own context)
  ctx4   : v_ctx input = seed latent 8 decoded with seed latents 2..7 (trainer's _pixel_gan_cond_context)
  off    : pixel-frame offset after the seed end of each stored frame = 4*l + 1 (frame 1 of the latent's 4)
  clip_g : CLIP scene group (index into GROUPS) of every real / fake / ctx frame; dino: DINOv2-L CLS of the same frames
l = 0, every, 2*every, ... < n_lat. Never decoded cold. Frames are for D training / metrics only; never rendered.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--index", required=True)
ap.add_argument("--long-dir", required=True, help="gen_long output dir of the frozen generator (…/out/long/<tag>)")
ap.add_argument("--action", default="REC")
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshard", type=int, default=1)
ap.add_argument("--every", type=int, default=4)
ap.add_argument("--n-lat", type=int, default=102)
ap.add_argument("--split-name", default=None, help="override the row's split (e.g. evalset)")
ap.add_argument("--with-future-only", action="store_true")
a = ap.parse_args()
out = Path(a.out) / "frames"
out.mkdir(parents=True, exist_ok=True)
dev = "cuda"
rows = json.load(open(a.index))["rows"]
rows = [r for r in rows if r.get("zarr") and r.get("offset") is not None]
if a.with_future_only:
    ok = {r["context_id"] for r in C.eval_rows(with_future=True, index=a.index)}
    rows = [r for r in rows if r["context_id"] in ok]
rows = rows[a.shard::a.nshard]
vae, clip, dino = C.load_vae(dev), C.Clip(dev), C.Dino(dev)
L = list(range(0, a.n_lat, a.every))
for r in rows:
    cid = r["context_id"]
    f = out / f"{cid}.pt"
    if f.exists():
        continue
    p = Path(a.long_dir) / f"{cid}_{a.action}_s0_long.pt"
    if not p.exists():
        print(f"[dec] missing rollout {p}", flush=True)
        continue
    off = int(r["offset"])
    real = C.zlat(r["zarr"], off, off + C.SEED_LAT + a.n_lat)
    if int(real.shape[0]) != C.SEED_LAT + a.n_lat:
        print(f"[dec] short real future {cid}", flush=True)
        continue
    d = torch.load(p, map_location="cpu", weights_only=False)
    bseed = torch.load(r["bundle"], map_location="cpu", weights_only=False)["seed"].float().reshape(-1, *real.shape[-3:])
    com = d["committed"].float().reshape(-1, *real.shape[-3:])[:a.n_lat]
    if int(com.shape[0]) < a.n_lat:
        print(f"[dec] short rollout {cid} {tuple(com.shape)}", flush=True)
        continue
    fake = torch.cat([bseed, com])
    fr_r = np.stack([C.decode_latent_frames(vae, real, C.SEED_LAT + l, dev) for l in L])
    fr_f = np.stack([C.decode_latent_frames(vae, fake, C.SEED_LAT + l, dev) for l in L])
    ctx4 = C.decode_ctx_frames(vae, real, dev)
    allx = np.concatenate([fr_r, fr_f, ctx4])
    ce, de = [], []
    for i in range(0, len(allx), 16):
        x = C.u8_to_pm1(allx[i:i + 16], dev)
        ce.append(clip.embed(x).cpu())
        de.append(dino(x).cpu())
    ce, de = torch.cat(ce), torch.cat(de)
    g = clip.group(ce)
    n = len(L)
    torch.save({"cid": cid, "scene": r.get("scene"), "group": C.GROUP.get(r.get("scene") or "", "?"),
                "split": a.split_name or r.get("split", "train"),
                "real": torch.from_numpy(fr_r), "fake": torch.from_numpy(fr_f), "ctx4": torch.from_numpy(ctx4),
                "off": torch.tensor([4 * l + 1 for l in L]),
                "clip_g": {"real": g[:n], "fake": g[n:2 * n], "ctx": g[2 * n:]},
                "dino": {"real": de[:n], "fake": de[n:2 * n], "ctx": de[2 * n:]},
                "clip_kind": clip.kind, "gen_ckpt": d.get("ckpt")}, f)
    print(f"[dec] {cid} {n} frames", flush=True)
print("[dec] shard done", flush=True)
