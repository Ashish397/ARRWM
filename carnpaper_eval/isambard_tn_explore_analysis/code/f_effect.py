#!/usr/bin/env python3
"""Dec-15 (user: "show me what effect F has on the video ... apply F off of a fully trained 1d model ... at every stage in
post"). Takes run 1d's F (forward noiser, step-1000 checkpoint) and applies it, after the fact, to every 3-latent chunk
of two 60-s eval streams of a held-out ride, exactly as training applies it at commit:
    chunk c (0-based, the 3 seed chunks are c = 0, 1, 2 and stay untouched)
    level  = min(c - 2, 16)          (training: chunk index - (num_seed - 1), capped at max_carn_step)
    z_c   <- z_c + F(z_c; min(level + 2, 16))      (gap 2, alpha 1, no cap; F conditioned on the output level)
Streams: REAL footage latents and run 1d s1000's own 60-s rollout (true actions, pinned inference). Video, 6 panels:
    REAL | REAL + F | F's change on REAL (128 + 3 x difference, so colour casts show as colour)
    1d   | 1d + F   | F's change on 1d
Each stream is decoded as one warm stream (decode_video with the 6 true preceding latents).
    python f_effect.py OUT_DIR CKPT_FULL TAG_DIR cid ...
"""
import json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, "/scratch/u6ye/as1748.u6ye/ARRWM")
from utils.wan_wrapper import WanVAEWrapper, decode_video
from utils.zarr_dataset import ZarrRideDataset
from model.forward_noiser import ForwardNoiser

out, ckpt, tagdir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); cids = sys.argv[4:]
out.mkdir(parents=True, exist_ok=True)
FB = "/projects/u6ye/fbots/frodobots_encoded"
rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
wan = Path("/scratch/u6ye/as1748.u6ye/frodobots"); root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()
raw = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
fsd = {k.replace("_fsdp_wrapped_module.", "").replace("module.", ""): v for k, v in raw["forward_noiser"].items()}
nb = 1 + max(int(k.split(".")[1]) for k in fsd if k.startswith("blocks."))
ms = next((int(v.shape[0]) - 1 for k, v in fsd.items() if k.endswith("emb.weight") and v.dim() == 2), 16)
F = ForwardNoiser(latent_channels=int(fsd["out_proj.weight"].shape[0]), hidden_dim=int(fsd["out_proj.weight"].shape[1]),
                  num_blocks=nb, max_carn_step=ms)
F.load_state_dict(fsd, strict=True); F = F.to("cuda", torch.bfloat16).eval().requires_grad_(False); del raw
print(f"[F] loaded from {ckpt}: blocks {nb}, max level {ms}", flush=True)


def zl(z, lo, hi):
    return ZarrRideDataset.load_latent_chunk(f"{FB}/{z}", lo, hi).float()


def apply_f(lat):                      # lat [T, C, h, w], T = 9 + 3k
    o = lat.clone(); rel = []
    for c in range(3, lat.shape[0] // 3):
        lvl = min(min(c - 2, ms) + 2, ms)
        x = lat[3 * c:3 * c + 3][None].to("cuda", torch.bfloat16)
        with torch.no_grad():
            d = F(x, torch.full((1,), lvl, dtype=torch.long, device="cuda"), residual=False).float()[0].cpu()
        o[3 * c:3 * c + 3] = lat[3 * c:3 * c + 3] + d
        rel.append(float(d.norm() / lat[3 * c:3 * c + 3].norm()))
    return o, rel


def dec(lat, z, lo):
    ctx = zl(z, lo - 6, lo)[None].to("cuda", torch.bfloat16)
    with torch.no_grad():
        return decode_video(vae, lat[None].to("cuda", torch.bfloat16), context=ctx)


def label(img, t, x, y, s=0.8, col=(255, 255, 255)):
    (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
    cv2.rectangle(img, (x - 6, y - th - 8), (x + tw + 6, y + 8), (0, 0, 0), -1)
    cv2.putText(img, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, s, col, 2, cv2.LINE_AA)


for cid in cids:
    row = rows[cid]; z = row["zarr"]; off = int(row["offset"])
    rec = torch.load(tagdir / f"{cid}_TRUE_s0_long.pt", map_location="cpu", weights_only=False)
    lo = int(rec["seed_lo"]); ngen = len(rec["true_actions"])
    gen = torch.cat([rec["seed_latents"].float(), rec["committed"].float().reshape(-1, *rec["seed_latents"].shape[-3:])])
    real = zl(z, off, off + 9 + 3 * ngen)
    real_f, rr = apply_f(real); gen_f, rg = apply_f(gen)
    print(f"[F] {cid}: F's relative change per chunk, real mean {np.mean(rr):.3f} max {np.max(rr):.3f}; "
          f"1d rollout mean {np.mean(rg):.3f} max {np.max(rg):.3f}", flush=True)
    V = [dec(real, z, off), dec(real_f, z, off), None, dec(gen, z, lo), dec(gen_f, z, lo), None]
    T = min(len(v) for v in V if v is not None)
    V[2] = np.clip(128 + 3 * (V[1][:T].astype(np.int16) - V[0][:T].astype(np.int16)), 0, 255).astype(np.uint8)
    V[5] = np.clip(128 + 3 * (V[4][:T].astype(np.int16) - V[3][:T].astype(np.int16)), 0, 255).astype(np.uint8)
    H, W = V[0].shape[1:3]; G = 6; TOP = 70
    labs = ["REAL footage", "REAL + F on every chunk", "F's change on REAL (x3, grey = none)",
            "Run 1d s1000 rollout", "Run 1d rollout + F on every chunk", "F's change on 1d (x3, grey = none)"]
    fr = np.zeros((T, TOP + 2 * H + G, 3 * W + 2 * G, 3), np.uint8)
    for t in range(T):
        for i in range(6):
            y, x = TOP + (i // 3) * (H + G), (i % 3) * (W + G)
            fr[t, y:y + H, x:x + W] = V[i][t]
            label(fr[t], labs[i], x + 12, y + 30)
            s = (t - 36) / 16.0
            label(fr[t], f"t={max(s, 0):05.2f}s" + (" seed (F off)" if t < 36 else ""), x + 12, y + H - 14, 0.55)
        label(fr[t], "F from run 1d step 1000 added to every chunk after the seed, at its training drift level (depth + 2)",
              20, 30, 0.7, (255, 230, 0))
        label(fr[t], f"held-out ride {cid}  |  60 s, true actions", 20, 60, 0.55)
    HH, WW = fr.shape[1:3]
    p = subprocess.Popen(["/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-s", f"{WW}x{HH}", "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "28",
                          "-pix_fmt", "yuv420p", "-vf", "scale=1872:-2", str(out / f"f_effect_{cid}.mp4")], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(fr).tobytes()); p.stdin.close(); p.wait()
    print(f"[F] done {out / f'f_effect_{cid}.mp4'} frames {T}", flush=True)
