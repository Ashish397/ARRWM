"""Decode a seed clip per window of a windows JSON (list of {uid, ride, offset}).

Same recipe as utils/decode_seed_windows.py / make_seed65_local.py: 17 dataset
latents at the offset (ZarrRideDataset.load_latent_chunk, the convention the E1
scripts use) -> self-seeded Wan VAE decode -> first 65 frames @16 fps, plus a
frame-0 PNG. Files: <out>/seed65_<uid>.mp4, <out>/seed65_<uid>_f0.png,
<out>/seed_manifest.json. Rides are looked up in --roots in order.
  python make_seed_set.py --windows experiments/e1/scene_shortlist/e1_32_windows.json \
      --out analysis/eval_final/seed65_e1
"""
import argparse
import json
import os
import sys

os.environ.setdefault("ARRWM_ACTION_ENCODER", "pca_raw")
import torch
import imageio.v2 as imageio
from PIL import Image

ARR = "/home/ashish/ARRWM"
sys.path.insert(0, ARR)
import utils.wan_wrapper as ww  # noqa: E402
ww._default_wan_model_path = "/home/ashish/Wan2.1/"
from utils.wan_wrapper import WanVAEWrapper  # noqa: E402
from utils.zarr_dataset import ZarrRideDataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--roots", default=os.path.expanduser("~/frodobots/frodobots_encoded")
                    + ",/home/ashish/ARRWM_data/frodobots_encoded")
    ap.add_argument("--nlat", type=int, default=17)
    a = ap.parse_args()
    roots = a.roots.split(",")
    wins = json.load(open(a.windows))
    os.makedirs(a.out, exist_ok=True)
    vae = WanVAEWrapper().eval().requires_grad_(False).to("cuda", torch.bfloat16)
    manifest = {}
    for i, w in enumerate(wins):
        uid = str(w.get("uid", f"r{i:02d}")); off = int(w["offset"])
        zp = next((os.path.join(r, w["ride"]) for r in roots if os.path.isdir(os.path.join(r, w["ride"]))), None)
        if zp is None:
            raise FileNotFoundError(f"{uid}: ride {w['ride']} not found under {roots}")
        outp = os.path.join(a.out, f"seed65_{uid}.mp4")
        if not os.path.exists(outp):
            lat = ZarrRideDataset.load_latent_chunk(zp, off, off + a.nlat)
            lt = lat.unsqueeze(0).to("cuda", torch.bfloat16)
            with torch.no_grad():
                px = vae.decode_to_pixel(lt, seed_first=True)[0].float()
            v = ((px + 1.0) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()[:65]
            imageio.mimwrite(outp, list(v), fps=16, quality=8, macro_block_size=1)
            Image.fromarray(v[0]).save(os.path.join(a.out, f"seed65_{uid}_f0.png"))
            print(f"[seed] {uid} frames={len(v)} ride={w['ride']} off={off}", flush=True)
        manifest[uid] = {"ride": w["ride"], "offset": off, "zarr": zp, "index": i}
    json.dump(manifest, open(os.path.join(a.out, "seed_manifest.json"), "w"), indent=1)
    print("[seed] DONE", len(manifest))


if __name__ == "__main__":
    main()
