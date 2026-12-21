#!/usr/bin/env python3
"""Recover an eval window's source zarr from a rendered seed frame.

The copied evaluation videos do not retain their ``phaseA_windows.json``
sidecar.  Rebuild the deterministic low-motion candidate pool from the local
FrodoBots mirror, decode its best candidates, and rank them against a target
video frame.  This restores the ride, offset, caption and motion conditioning
instead of extending a compressed generated clip as if it were ground truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import zarr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.zarr_dataset import (
    _PCA_RAW_SCALES,
    _encode_motion_pca_raw,
    _load_aligned_motion_for_zarr,
    _motion_capped_latents,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--encoded-root", default="/home/ashish/frodobots/frodobots_encoded")
    ap.add_argument("--motion-root", default="/home/ashish/frodobots/frodobots_motion")
    ap.add_argument("--training-windows", default="paper_assets/v14d_train_windows.json")
    ap.add_argument("--ss-vae", default="action_query/checkpoints/ss_vae_8free.pt")
    ap.add_argument("--top", type=int, default=128)
    ap.add_argument("--output", default="analysis/eval_final/r08_recovered_candidates.json")
    args = ap.parse_args()

    train_payload = json.load(open(args.training_windows, "r", encoding="utf-8"))
    trained = {Path(w["zarr_path"]).name for w in train_payload["windows"]}
    ss = torch.load(args.ss_vae, map_location="cpu", weights_only=False)
    mean = np.asarray(ss["pca_mean"], dtype=np.float64)
    comp = np.asarray(ss["pca_comp"], dtype=np.float64)
    motion_root = Path(args.motion_root)

    candidates = []
    zarr_paths = sorted(Path(args.encoded_root).glob("*.zarr"))
    for i, zp in enumerate(zarr_paths):
        if zp.name in trained:
            continue
        try:
            attrs = dict(zarr.open_group(str(zp), mode="r").attrs)
            n_zarr = int(zarr.open_group(str(zp), mode="r")["latents"].shape[0])
            nlat = min(n_zarr, _motion_capped_latents(attrs, motion_root))
            if nlat < 30:
                continue
            motion = _load_aligned_motion_for_zarr(attrs, nlat, motion_root)
            starts = sorted(set(np.linspace(0, nlat - 27, 8).astype(int).tolist()))
            for off in starts:
                chunk_motion = motion[off:off + 27:3]
                raw = _encode_motion_pca_raw(chunk_motion, mean, comp, n_out=8)
                sq = np.tanh(raw / _PCA_RAW_SCALES[: raw.shape[-1]])
                ego = float(np.hypot(sq[:, 0], sq[:, 1]).mean())
                candidates.append({"ride": zp.name, "zarr_path": str(zp),
                                   "offset": int(off), "ego": ego})
        except Exception:
            continue
        if i and i % 200 == 0:
            print(f"[recover] scanned {i}/{len(zarr_paths)} rides", flush=True)

    # Phase A takes the lowest-ego window from each distinct ride.
    distinct = []
    seen = set()
    for c in sorted(candidates, key=lambda x: x["ego"]):
        if c["ride"] in seen:
            continue
        seen.add(c["ride"])
        distinct.append(c)
        if len(distinct) >= args.top:
            break

    # Decode each three-latent seed using the same Wan VAE and compare the
    # first rendered frame.  Exact source matches remain obvious despite mp4
    # compression; store both MAE and normalized grayscale correlation.
    import imageio.v2 as imageio
    import utils.wan_wrapper as ww
    from utils.wan_wrapper import WanVAEWrapper

    target_reader = imageio.get_reader(args.target)
    target = np.asarray(target_reader.get_data(0))
    target_reader.close()
    target = cv2.resize(target, (832, 480), interpolation=cv2.INTER_AREA)
    target_small = cv2.resize(target, (208, 120), interpolation=cv2.INTER_AREA).astype(np.float32)

    ww._default_wan_model_path = "/home/ashish/Wan2.1/"
    vae = WanVAEWrapper().to("cuda", torch.bfloat16).eval()
    for j, c in enumerate(distinct):
        g = zarr.open_group(c["zarr_path"], mode="r")
        lat = np.asarray(g["latents"][c["offset"]:c["offset"] + 3]).astype(np.float32)
        lt = torch.from_numpy(lat).unsqueeze(0).to("cuda", torch.bfloat16)
        with torch.no_grad():
            px = vae.decode_to_pixel(lt, seed_first=True)[0, 0].float()
        frame = ((px + 1.0) * 127.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        small = cv2.resize(frame, (208, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
        c["pixel_mae"] = float(np.abs(small - target_small).mean())
        a = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32).ravel()
        b = cv2.cvtColor(target_small.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32).ravel()
        a -= a.mean(); b -= b.mean()
        c["gray_corr"] = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))
        if j % 16 == 0:
            print(f"[recover] decoded {j}/{len(distinct)}", flush=True)

    ranked = sorted(distinct, key=lambda x: (x["pixel_mae"], -x["gray_corr"]))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(ranked, fh, indent=2)
        fh.write("\n")
    print(json.dumps(ranked[:12], indent=2))
    print(f"[recover] wrote {out}")


if __name__ == "__main__":
    main()
