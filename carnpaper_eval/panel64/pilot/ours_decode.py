"""Decode one of our rollouts (.pt from gen_long_true.py) to a plain mp4 with utils.wan_wrapper.decode_video (never cold:
FrodoBots = 6 true preceding latents, others = self-seed x3), same as analysis/code/multi_video.py. Seed frames are kept
at the start (33 frames)."""
import json, os, sys
from pathlib import Path
import numpy as np, torch, imageio
sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
from utils.wan_wrapper import WanVAEWrapper, decode_video
pt, outp, fb_root = sys.argv[1], sys.argv[2], sys.argv[3]
rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=Path("/home/ashish/Wan2.1/Wan2.1-T2V-1.3B")).to("cuda", torch.bfloat16).eval()
rec = torch.load(pt, map_location="cpu", weights_only=False); row = rows[rec["context_id"]]
seed = torch.load(row["bundle"], map_location="cpu", weights_only=False)["seed"].float(); seed = seed.reshape(-1, *seed.shape[-3:])
lat = torch.cat([seed, rec["committed"].float().reshape(-1, *seed.shape[-3:])]).to("cuda", torch.bfloat16)
ctx = None
if row.get("zarr") and row.get("offset") is not None and int(row["offset"]) >= 6:
    from utils.zarr_dataset import ZarrRideDataset
    off = int(row["offset"]); ctx = ZarrRideDataset.load_latent_chunk(f"{fb_root}/{row['zarr']}", off - 6, off).float()[None].to("cuda", torch.bfloat16)
fr = decode_video(vae, lat[None], context=ctx)
imageio.mimwrite(outp, fr, fps=16, quality=8, macro_block_size=1)
print("wrote", outp, fr.shape, "context", "true" if ctx is not None else "self-seed")
