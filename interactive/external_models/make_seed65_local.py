"""Regenerate the 32 phase-A seed clips locally (analysis/eval_final/seed65/).

Same recipe as utils/decode_seed_windows.py (cluster): 17 dataset latents at the
window offset -> self-seeded Wan VAE decode -> first 65 frames @16 fps, plus
seed65_rNN_f0.png (frame 0) for single-image baselines.

Rides missing from the local encoded mirror fall back to the one-chunk seed
latents stored in analysis/eval_final/phaseB_seed_bundle.pt (3 latents), which
decode to 12 real frames; the decoder's duplicated first frame is KEPT for those
so the clip has 13 frames (minWM reads 13). Those windows are marked in
seed65_manifest.json with "from_bundle": true.

Never overwrites an existing seed65_rNN.mp4; for r08 (already present) it writes
seed65_r08_regen_check.mp4 and reports the frame-0 difference instead.
"""
import json
import os
import sys

os.environ.setdefault("ARRWM_ACTION_ENCODER", "pca_raw")
import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image

ARR = "/home/ashish/ARRWM"
sys.path.insert(0, ARR)
ENC = os.path.expanduser("~/frodobots/frodobots_encoded")
OUT = f"{ARR}/analysis/eval_final/seed65"
NLAT = 17

import utils.wan_wrapper as ww  # noqa: E402
ww._default_wan_model_path = "/home/ashish/Wan2.1/"
from utils.wan_wrapper import WanVAEWrapper  # noqa: E402
from utils.zarr_dataset import ZarrRideDataset  # noqa: E402


def decode(vae, lat):                      # lat [T, C, H, W] float32
    lt = lat.unsqueeze(0).to("cuda", torch.bfloat16)
    with torch.no_grad():
        px = vae.decode_to_pixel(lt, seed_first=True)[0].float()   # [F, 3, H, W], dup frame already dropped
    v = ((px + 1.0) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    return v


def main():
    os.makedirs(OUT, exist_ok=True)
    wins = json.load(open(f"{ARR}/analysis/eval_final/phaseA_windows.json"))
    bundle = torch.load(f"{ARR}/analysis/eval_final/phaseB_seed_bundle.pt", map_location="cpu", weights_only=False)
    vae = WanVAEWrapper().eval().requires_grad_(False).to("cuda", torch.bfloat16)
    manifest = {}
    for wi, w in enumerate(wins):
        ride = w["ride"]; off = int(w["offset"]); zp = os.path.join(ENC, ride)
        tag = f"r{wi:02d}"
        entry = {"ride": ride, "offset": off}
        if os.path.isdir(zp):
            lat = ZarrRideDataset.load_latent_chunk(zp, off, off + NLAT)
            v = decode(vae, lat)[:65]
            entry["from_bundle"] = False
            b = bundle[wi]
            if b["idx"] == wi and os.path.basename(b["zarr_path"]) == ride:
                d = (b["seed"].float() - lat[:3]).abs().max().item()
                entry["bundle_vs_zarr_maxabs"] = float(d)
        else:
            b = bundle[wi]
            assert b["idx"] == wi and os.path.basename(b["zarr_path"]) == ride, (wi, ride, b["zarr_path"])
            lat = b["seed"].float()                                   # [3, C, H, W]
            # keep the decoder's duplicated first frame so the clip has 13 frames
            lt = torch.cat([lat[:1], lat], dim=0).unsqueeze(0).to("cuda", torch.bfloat16)
            with torch.no_grad():
                px = vae.decode_to_pixel(lt)[0].float()
            v = ((px + 1.0) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
            entry["from_bundle"] = True
        outp = os.path.join(OUT, f"seed65_{tag}.mp4")
        if os.path.exists(outp):
            chk = os.path.join(OUT, f"seed65_{tag}_regen_check.mp4")
            imageio.mimwrite(chk, list(v), fps=16, quality=8, macro_block_size=1)
            old = np.asarray(imageio.get_reader(outp).get_data(0)).astype(np.float32)
            new = v[0].astype(np.float32)
            if old.shape == new.shape:
                entry["regen_frame0_mae_vs_existing"] = float(np.abs(old - new).mean())
            print(f"[seed65] {tag} exists; wrote check clip, frame0 MAE vs existing = {entry.get('regen_frame0_mae_vs_existing')}", flush=True)
        else:
            imageio.mimwrite(outp, list(v), fps=16, quality=8, macro_block_size=1)
            Image.fromarray(v[0]).save(os.path.join(OUT, f"seed65_{tag}_f0.png"))
            print(f"[seed65] saved {tag} frames={len(v)} ride={ride} off={off} bundle={entry['from_bundle']}", flush=True)
        entry["frames"] = int(len(v))
        manifest[tag] = entry
    json.dump(manifest, open(os.path.join(OUT, "seed65_manifest.json"), "w"), indent=1)
    print("[seed65] DONE")


if __name__ == "__main__":
    main()
