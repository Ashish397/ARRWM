#!/usr/bin/env python3
"""N-panel side-by-side of 60 s rollouts (gen_long.py outputs, same context and noise). Real seed + committed chunks of each
rollout are decoded as one stream with utils.wan_wrapper.decode_video (Dec-13 decoding rule, CLAUDE.md): FrodoBots rides are
warmed with their 6 TRUE preceding latents from the zarr, other datasets with 3 self-replicas -- never a cold start (the
cold start caused the horizontal banding at the start of every earlier video). Labels, a running time stamp and (with
--randseg-seed) the commanded action are drawn with OpenCV, encoded with ffmpeg (H.264, 16 fps).
   python multi_video.py --out OUT.mp4 --pt A.pt B.pt ... --labels "A" "B" ...
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import torch
sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
from utils.wan_wrapper import WanVAEWrapper, decode_video  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--pt", nargs="+", required=True)
ap.add_argument("--labels", nargs="+", required=True); ap.add_argument("--crf", type=int, default=20)
ap.add_argument("--ffmpeg", default="ffmpeg")
ap.add_argument("--no-seed-label", action="store_true", help="panels have different numbers of real chunks")
ap.add_argument("--randseg-seed", type=int, default=None, help="burn gen_long RANDSEG commands (same RNG), e.g. 0")
ap.add_argument("--seg-len", type=int, default=8, help="RANDSEG segment length in chunks")
ap.add_argument("--fb-root", default="/projects/u6ye/fbots/frodobots_encoded")
a = ap.parse_args()
assert len(a.pt) == len(a.labels)
rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
wan = Path(os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1").rstrip("/"))
root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()


def frames(p):
    rec = torch.load(p, map_location="cpu", weights_only=False)
    seed = torch.load(rows[rec["context_id"]]["bundle"], map_location="cpu", weights_only=False)["seed"].float()
    seed = seed.reshape(-1, *seed.shape[-3:])
    if "seed_chunks" in rec:      # gen_latents output: only the first k real chunks precede the generated ones
        seed = seed[:3 * int(rec["seed_chunks"])]
    lat = torch.cat([seed, rec["committed"].float().reshape(-1, *seed.shape[-3:])]).to("cuda", torch.bfloat16)
    row = rows[rec["context_id"]]
    ctx, src = None, "self-seed x3"
    if row.get("zarr") and row.get("offset") is not None and int(row["offset"]) >= 6:
        from utils.zarr_dataset import ZarrRideDataset
        off = int(row["offset"])
        ctx = ZarrRideDataset.load_latent_chunk(f"{a.fb_root}/{row['zarr']}", off - 6, off).float()[None].to(
            "cuda", torch.bfloat16)
        src = f"6 true preceding latents ({row['zarr']} [{off - 6}:{off}])"
    fr_u8 = decode_video(vae, lat[None], context=ctx)
    nseed = 4 * int(seed.shape[0])
    chunk_of = np.arange(len(fr_u8)) // 12
    print(f"[vid] {rec['context_id']}: decode warm-up = {src}", flush=True)
    return fr_u8, (rec["context_id"], nseed, chunk_of)


vids, cids = zip(*[frames(p) for p in a.pt])
assert len({c[0] for c in cids}) == 1, cids
NSEED = cids[0][1]; CHUNK_OF = cids[0][2]
T = min(len(v) for v in vids)
H, W = vids[0].shape[1:3]
gap = np.full((T, H, 6, 3), 255, np.uint8)
parts = []
for i, v in enumerate(vids):
    parts += ([gap] if i else []) + [v[:T]]
fr = np.ascontiguousarray(np.concatenate(parts, axis=2))


def label(img, text, x, y, scale=0.7):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + bl + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


CMD = None
if a.randseg_seed is not None:      # same RNG as gen_long.py --action RANDSEG (and the old overlay_cmds.py)
    import hashlib, random
    MOVE = ["F", "FR", "R", "BR", "B", "BL", "L", "FL"]
    WORD = {"F": "FORWARD", "FR": "FORWARD-RIGHT", "R": "RIGHT", "BR": "BACK-RIGHT", "B": "BACK", "BL": "BACK-LEFT",
            "L": "LEFT", "FL": "FORWARD-LEFT"}
    _r = random.Random(int(hashlib.sha256(f"randseg:{cids[0][0]}:{a.randseg_seed}".encode()).hexdigest()[:12], 16))
    seq, prev = [], None
    while len(seq) < 64:
        k = _r.choice([m for m in MOVE if m != prev]); prev = k; seq.append(k)
    CMD = [WORD[k] for k in seq]
for t in range(T):
    for i, lb in enumerate(a.labels):
        label(fr[t], lb, 10 + i * (W + 6), 28)
    if CMD is not None and t >= NSEED:
        txt = "command  " + CMD[(t - NSEED) // (12 * a.seg_len)]
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        x = (fr.shape[2] - tw) // 2
        cv2.rectangle(fr[t], (x - 6, H - 52), (x + tw + 6, H - 22), (0, 0, 0), -1)
        cv2.putText(fr[t], txt, (x, H - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 230, 0), 2, cv2.LINE_AA)
    s = t / 16.0
    label(fr[t], f"t={int(s // 60):d}:{s % 60:05.2f}  chunk {int(CHUNK_OF[t])}" + ("" if a.no_seed_label else f"  ({'real seed' if t < NSEED else 'generated'})"), 10, H - 12, 0.6)
HH, WW = fr.shape[1:3]
pad = ["-vf", f"pad={WW + WW % 2}:{HH + HH % 2}"] if (WW % 2 or HH % 2) else []
p = subprocess.Popen([a.ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WW}x{HH}", "-r", "16",
                      "-i", "-", *pad, "-c:v", "libx264", "-crf", str(a.crf), "-preset", "slow", "-pix_fmt", "yuv420p", a.out],
                     stdin=subprocess.PIPE)
p.stdin.write(fr.tobytes()); p.stdin.close(); p.wait()
print("[vid] done", cids[0][0], "seed_frames", NSEED, "frames", T, "rc", p.returncode, a.out, flush=True)
