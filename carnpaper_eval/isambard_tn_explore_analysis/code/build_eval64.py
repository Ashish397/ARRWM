#!/usr/bin/env python3
"""Dec-15 eval-64 step 2: for every candidate window write the seed bundle gen_long_true.py reads (9 real seed latents
+ the 3 chunk-grain true actions of the seed) and decode the window's REAL 60 s (one warm stream, 6 true preceding
latents as context) to <OUT>/real/<cid>.mp4 for the face check.
    python build_eval64.py CANDIDATES.json OUT_DIR
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/scratch/u6ye/as1748.u6ye/ARRWM")
from utils.wan_wrapper import WanVAEWrapper, decode_video
from utils.zarr_dataset import ZarrRideDataset
from true_actions import ride_actions, ENC

cand = json.load(open(sys.argv[1]))["rows"]; out = Path(sys.argv[2])
(out / "bundles").mkdir(parents=True, exist_ok=True); (out / "real").mkdir(exist_ok=True)
wan = Path("/scratch/u6ye/as1748.u6ye/frodobots"); root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()
FF = "/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/ffmpeg"
rows = []
for r in cand:
    cid, z, off = r["context_id"], r["zarr"], int(r["offset"])
    lat = ZarrRideDataset.load_latent_chunk(str(ENC / z), off - 6, off + 249).float()      # 6 context + 9 seed + 240
    act = np.asarray(ride_actions(z, off + 249))
    sa = torch.tensor(act[[off, off + 3, off + 6]], dtype=torch.float32)
    bp = out / "bundles" / f"{cid}.pt"
    torch.save({"context_id": cid, "dataset": "FrodoBots", "panel_id": "eval64-dec15", "seed": lat[6:15].clone(),
                "seed_latent_frames": 9, "seed_actions": sa, "actions": sa.clone(), "scene": r["scene"],
                "source_zarr": z, "source_offset": off}, bp)
    with torch.no_grad():
        fr = decode_video(vae, lat[6:][None].to("cuda", torch.bfloat16), context=lat[:6][None].to("cuda", torch.bfloat16))
    H, W = fr.shape[1:3]
    p = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "16", "-i", "-",
                          "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p", str(out / "real" / f"{cid}.mp4")], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(fr).tobytes()); p.stdin.close(); p.wait()
    rows.append({**{k: r[k] for k in ("context_id", "zarr", "offset", "scene", "stationary", "moving_frac", "source")},
                 "dataset": "FrodoBots", "bundle": str(bp), "seed_actions": sa.tolist()})
    print(f"[e64] {cid} {z}@{off} frames {len(fr)}", flush=True)
json.dump({"panel_id": "eval64-dec15-candidates", "rows": rows}, open(out / "candidates_index.json", "w"), indent=1)
print(f"[e64] done {len(rows)}")
