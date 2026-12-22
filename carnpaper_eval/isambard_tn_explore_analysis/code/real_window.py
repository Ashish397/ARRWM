#!/usr/bin/env python3
"""Dec-15: decode the REAL footage of a training window (zarr, w0, n latents) as one warm stream (decoding rule: true
preceding latents as context when w0 > 0; at w0 = 0 the ride's own head latent starts the stream). 4 frames per latent.
    python real_window.py OUT_DIR zarr:w0:nlat:name ...
"""
import subprocess, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/scratch/u6ye/as1748.u6ye/ARRWM")
from utils.wan_wrapper import WanVAEWrapper, decode_video
from utils.zarr_dataset import ZarrRideDataset
FB = "/projects/u6ye/fbots/frodobots_encoded"
wan = Path("/scratch/u6ye/as1748.u6ye/frodobots")
root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for spec in sys.argv[2:]:
    z, w0, n, name = spec.split(":"); w0, n = int(w0), int(n)
    lat = ZarrRideDataset.load_latent_chunk(f"{FB}/{z}", w0, w0 + n).float()[None].to("cuda", torch.bfloat16)
    ctx = None
    if w0 > 0:
        k = min(6, w0)
        ctx = ZarrRideDataset.load_latent_chunk(f"{FB}/{z}", w0 - k, w0).float()[None].to("cuda", torch.bfloat16)
    with torch.no_grad():
        fr = decode_video(vae, lat, context=ctx)
    H, W = fr.shape[1:3]
    p = subprocess.Popen(["/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "20",
                          "-pix_fmt", "yuv420p", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(fr).tobytes()); p.stdin.close(); p.wait()
    print(f"[real] {name} {z} [{w0}:{w0 + n}] frames={len(fr)} ctx={0 if ctx is None else ctx.shape[1]}", flush=True)
