"""Real FrodoBots reference footage for the scorer, decoded with the same Wan VAE as our model's videos.
The zarrs are encoded in blocks of 151 latents (1 head latent + 150); raw latents 151b, 151b+1, 151b+2 are seam/corrupt.
A 60-s window = two clean blocks (148 latents each = 37 s) joined, each decoded as one warm stream (self-seed x3 because the
latents right before a clean block are seam latents). The 3-latent gap at the join (0.75 s) is recorded so measures can skip it.
usage: python real_decode.py <out dir> <windows per ride> <zarr> [<zarr> ...]"""
import sys, os, json, subprocess, numpy as np, torch, zarr
sys.path.insert(0, "/home/ashish/ARRWM")
from utils.wan_wrapper import WanVAEWrapper, decode_video
out, per = sys.argv[1], int(sys.argv[2]); os.makedirs(out, exist_ok=True)
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root="/home/ashish/Wan2.1/Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()
meta = {}
for zp in sys.argv[3:]:
    lat = zarr.open_group(zp, mode="r")["latents"]; nb = lat.shape[0] // 151
    blocks = list(range(1, nb - 1)); pick = blocks[:: max(1, len(blocks) // per)][:per] if blocks else []
    for b in pick:
        frs = []
        for bb in (b, b + 1):
            lo, hi = 151 * bb + 3, 151 * (bb + 1)                      # raw indices of the 148 clean latents
            x = torch.from_numpy(np.asarray(lat[lo:hi]).astype(np.float32))[None].to("cuda", torch.bfloat16)
            with torch.no_grad(): frs.append(decode_video(vae, x))
        name = f"fb_{os.path.basename(zp)[:-5]}_b{b}"; mp4 = f"{out}/{name}.mp4"
        v = np.concatenate(frs); h, w = v.shape[1:3]
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "16",
                              "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", mp4], stdin=subprocess.PIPE)
        p.stdin.write(v.tobytes()); p.stdin.close(); p.wait()
        meta[name] = dict(zarr=os.path.basename(zp), block=b, frames=len(v), join_s=len(frs[0]) / 16.0)
        print("REAL", name, len(v), "frames, join at", len(frs[0]) / 16.0, "s", flush=True)
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
