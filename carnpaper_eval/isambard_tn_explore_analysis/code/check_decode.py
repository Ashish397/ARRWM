"""Verify the Dec-13 decode rule on a real eval ride: error of the first chunk vs a long-history reference decode.
   old = cold cached decode (what multi_video did); self3 = 3 self-replicas; ctx6 = 6 true preceding latents."""
import os, sys, json, torch, numpy as np
sys.path.insert(0, os.environ["ARRWM_ROOT"])
from utils.wan_wrapper import WanVAEWrapper, decode_video
from utils.zarr_dataset import ZarrRideDataset
from pathlib import Path
wan = Path(os.environ["ARRWM_WAN"]); root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()
rows = {r["context_id"]: r for r in json.load(open(os.environ["ARRWM_BUNDLES"]))["rows"]}
for cid in ["fb-plaza-20240304015256", "fb-campus-20240315080830"]:
    r = rows[cid]; zp = f"/projects/u6ye/fbots/frodobots_encoded/{r['zarr']}"; off = int(r["offset"])
    L = lambda a, b: ZarrRideDataset.load_latent_chunk(zp, a, b).float()[None].to("cuda", torch.bfloat16)
    seed = L(off, off + 9)
    ref = decode_video(vae, seed, context=L(off - 9, off)).astype(np.float32)          # 9 true latents of history
    vae.model.clear_cache()
    old = []
    with torch.no_grad():
        for c in range(3):
            px = vae.decode_to_pixel(seed[:, 3 * c:3 * c + 3], use_cache=True)[0]
            old.append(((px.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    vae.model.clear_cache()
    old = np.concatenate(old).astype(np.float32)            # cold start: first latent -> 1 frame (33 frames)
    s3 = decode_video(vae, seed).astype(np.float32)
    c6 = decode_video(vae, seed, context=L(off - 6, off)).astype(np.float32)
    def band(x):  # horizontal banding: row-mean jumps vs column-mean jumps on the first 4 frames
        f = x[:4].mean(-1); rm = np.abs(np.diff(f.mean(2), axis=1)).mean(); cm = np.abs(np.diff(f.mean(1), axis=1)).mean()
        return rm / max(cm, 1e-6)
    o = old[1:]  # align: cold start has 1 frame for latent 0 (ref has 4); compare old[1:] with ref[4:]
    print(f"{cid}: frames ref {len(ref)} old {len(old)} self3 {len(s3)} ctx6 {len(c6)}")
    print(f"  mean |err| vs ref, first 8 shown frames:  OLD(cold) {np.abs(o[:8]-ref[4:12]).mean():.2f}  "
          f"SELF3 {np.abs(s3[:8]-ref[:8]).mean():.2f}  CTX6 {np.abs(c6[:8]-ref[:8]).mean():.2f}  (/255)")
    print(f"  frame-0 err: OLD {np.abs(o[0]-ref[4]).mean():.2f}  SELF3 {np.abs(s3[0]-ref[0]).mean():.2f}  CTX6 {np.abs(c6[0]-ref[0]).mean():.2f}"
          f" | later frames (25-33) OLD {np.abs(o[24:32]-ref[28:36]).mean():.2f} CTX6 {np.abs(c6[25:33]-ref[25:33]).mean():.2f}")
    print(f"  banding score first 4 frames: REF {band(ref):.2f} OLD {band(o):.2f} SELF3 {band(s3):.2f} CTX6 {band(c6):.2f}")
print("CHECK DONE")
