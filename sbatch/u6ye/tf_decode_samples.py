"""Decode smoke recordings to PNG strips: GT context vs teacher-forced x0.

The point of the comparison: every block is denoised with GT context and GT
actions, so the teacher-forced output should TRACK the ground truth closely.
Visible drift would mean the teacher forcing is not wired correctly.

Face rule (CLAUDE.md): FrodoBots footage is real street video. Nothing produced
here is published or shown until a human has reviewed it for visible faces; a
window containing any is replaced, not blurred.
"""
import glob, os, sys
import numpy as np
import torch

SM = os.environ["SM"]
WAN = os.environ["WAN"]
OUTD = os.path.join(SM, "review")
os.makedirs(OUTD, exist_ok=True)

from utils.wan_wrapper import WanVAEWrapper
from utils.zarr_dataset import ZarrRideDataset

vae = WanVAEWrapper(model_path=WAN) if "model_path" in WanVAEWrapper.__init__.__code__.co_varnames \
      else WanVAEWrapper()
vae = vae.to("cuda").eval()


def decode(lat):
    """[F,C,H,W] latents -> uint8 [F,H,W,3]. One clear_cache up front, then the
    cached path -- never a per-chunk decode_to_pixel loop (known artifact)."""
    x = lat.unsqueeze(0).to("cuda", torch.float32)
    with torch.no_grad():
        try:
            vae.model.clear_cache()
        except Exception:
            pass
        px = vae.decode_to_pixel(x, use_cache=True)
    px = px[0].float().clamp(-1, 1).add(1).mul(127.5).byte().cpu()
    if px.shape[1] == 3:                 # [F,3,H,W] -> [F,H,W,3]
        px = px.permute(0, 2, 3, 1)
    return px.numpy()


def strip(frames, every):
    sel = frames[::every][:6]
    return np.concatenate(list(sel), axis=1)


files = sorted(glob.glob(f"{SM}/*.pt"))[:3]
if not files:
    print("[decode] no recordings found"); sys.exit(1)

from PIL import Image
for f in files:
    d = torch.load(f, map_location="cpu", weights_only=False)
    F_ = d["num_frames"]; NFB = d["context_frames"]
    gen = d["trajectory"][-1].float()                       # teacher x0
    gt = ZarrRideDataset.load_latent_chunk(
        d["zarr_path"], d["window_offset"] + NFB, d["window_offset"] + NFB + F_).float()
    px_gen, px_gt = decode(gen), decode(gt)
    every = max(1, F_ // 6)
    img = np.concatenate([strip(px_gt, every), strip(px_gen, every)], axis=0)
    name = os.path.basename(f).replace(".pt", "")
    Image.fromarray(img).save(f"{OUTD}/{name}_gt_top_tf_bottom.png")
    err = float(np.abs(px_gt.astype(np.int16) - px_gen.astype(np.int16)).mean())
    print(f"[decode] {name}: mean|GT-TF| = {err:.1f}/255  -> {OUTD}/{name}_gt_top_tf_bottom.png")
print(f"[decode] wrote {len(files)} review strips to {OUTD}")
