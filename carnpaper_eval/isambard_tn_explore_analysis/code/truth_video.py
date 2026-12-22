#!/usr/bin/env python3
"""Grid video: REAL future | rollouts (gen_long_true.py --action TRUE outputs of one ride), true actions burned in.
Every stream is decoded as one warm stream with decode_video and its 6 TRUE preceding zarr latents (decoding rule).
Panels are aligned on the END of the real seed: all start at the last 3 real seed chunks (2.25 s), so a 7-chunk-seed
panel's extra 4 real chunks are decoded (they warm the stream) but not shown.
   python truth_video.py --out OUT.mp4 --pt A.pt B.pt ... --labels "A" "B" ... [--cols 3]
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import torch
sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
from utils.wan_wrapper import WanVAEWrapper, decode_video  # noqa: E402
from utils.zarr_dataset import ZarrRideDataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--pt", nargs="+", required=True)
ap.add_argument("--labels", nargs="+", required=True); ap.add_argument("--crf", type=int, default=30)
ap.add_argument("--cols", type=int, default=3); ap.add_argument("--ffmpeg", default="ffmpeg")
ap.add_argument("--cmdline", default="", help="burned in at the top of the video")
ap.add_argument("--fb-root", default="/projects/u6ye/fbots/frodobots_encoded")
ap.add_argument("--model", default="", help="checkpoint family (r1, r1d, ...) of the rollout panels; with train_rides.json the "
                "panels get an 'IN TRAINING DATA' stamp when that family trained on this ride (user, Dec-14)")
a = ap.parse_args()
assert len(a.pt) == len(a.labels)
rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
wan = Path(os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1").rstrip("/"))
root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()
NULL_THR = None


def zl(zname, lo, hi):
    return ZarrRideDataset.load_latent_chunk(f"{a.fb_root}/{zname}", lo, hi).float()


def dec(lat, zname, lo):
    ctx = zl(zname, lo - 6, lo)[None].to("cuda", torch.bfloat16)
    return decode_video(vae, lat[None].to("cuda", torch.bfloat16), context=ctx)


recs = [torch.load(p, map_location="cpu", weights_only=False) for p in a.pt]
cid = recs[0]["context_id"]; assert all(r["context_id"] == cid for r in recs)
row = rows[cid]; off = int(row["offset"]); zname = row["zarr"]
ngen = len(recs[0]["true_actions"]); ACT = recs[0]["true_actions"]
assert all(r["true_actions"] == ACT for r in recs)
vids = []
# real: the 3-chunk eval seed + the real future, from the zarr
vids.append(dec(zl(zname, off, off + 9 + 3 * ngen), zname, off))
for r in recs:
    ns = int(r["n_seed_chunks"]); lo = int(r["seed_lo"])
    lat = torch.cat([r["seed_latents"].float(), r["committed"].float().reshape(-1, *r["seed_latents"].shape[-3:])])
    fr = dec(lat, zname, lo)
    vids.append(fr[12 * (ns - 3):])
    print(f"[vid] {cid} {Path(a.pt[len(vids) - 2]).parent.name}: seed {ns} chunks, sink {r['sink']}, kv {r['kv_chunks']}", flush=True)
labels = ["REAL (true future)"] + list(a.labels)
_tr = json.loads((Path(__file__).resolve().parent / "train_rides.json").read_text()) if a.model else {}
IN_TRAIN = bool(a.model) and zname in _tr.get(a.model, [])
if IN_TRAIN:
    labels = [labels[0]] + [f"IN TRAINING DATA - {lb}" for lb in labels[1:]]
    print(f"[vid] {cid}: {a.model} trained on this ride -> IN TRAINING DATA stamp", flush=True)
T = min(len(v) for v in vids); H, W = vids[0].shape[1:3]; NSEED = 36
cols = a.cols; nrow = (len(vids) + cols - 1) // cols; G = 6; TOP = 70
fr = np.full((T, TOP + nrow * H + (nrow - 1) * G, cols * W + (cols - 1) * G, 3), 255, np.uint8)
for i, v in enumerate(vids):
    y, x = TOP + (i // cols) * (H + G), (i % cols) * (W + G)
    fr[:, y:y + H, x:x + W] = v[:T]
fr[:, :TOP] = 0


def label(img, text, x, y, scale=0.7, col=(255, 255, 255)):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + bl + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)


def words(t, s):
    nt = -0.023      # recorded throttle when the robot stands still (eval rides' stationary value)
    w = "FORWARD" if t - nt > 0.1 else ("BACK" if t - nt < -0.1 else "")
    if abs(s) > 0.1:
        w = (w + "-" if w else "TURN ") + ("LEFT" if s < 0 else "RIGHT")
    return w or "STOPPED"


for t in range(T):
    cv2.putText(fr[t], a.cmdline[:230], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    for i, lb in enumerate(labels):
        label(fr[t], lb, 10 + (i % cols) * (W + G), TOP + (i // cols) * (H + G) + 28,
              col=(255, 80, 80) if (IN_TRAIN and i > 0) else (255, 255, 255))
    if IN_TRAIN:
        txt = f"IN TRAINING DATA: {a.model} trained on this ride - do not compare"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(fr[t], (fr.shape[2] - tw - 20, 4), (fr.shape[2] - 4, 32), (176, 0, 0), -1)
        cv2.putText(fr[t], txt, (fr.shape[2] - tw - 12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    s = t / 16.0
    for i in range(len(vids)):
        x0, y0 = (i % cols) * (W + G), TOP + (i // cols) * (H + G)
        label(fr[t], f"t={s:05.2f}s " + ("real seed" if t < NSEED else "generated" if i else "real"), x0 + 10, y0 + H - 12, 0.55)
    if t >= NSEED:
        k = min((t - NSEED) // 12, ngen - 1); th, st = ACT[k]
        txt = f"true action  {words(th, st)}  (throttle {th:+.2f}, steer {st:+.2f})"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        label(fr[t], txt, (fr.shape[2] - tw) // 2, TOP - 12, 0.8, (255, 230, 0))
HH, WW = fr.shape[1:3]
pad = ["-vf", f"pad={WW + WW % 2}:{HH + HH % 2}"] if (WW % 2 or HH % 2) else []
p = subprocess.Popen([a.ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WW}x{HH}", "-r", "16",
                      "-i", "-", *pad, "-c:v", "libx264", "-crf", str(a.crf), "-preset", "medium", "-pix_fmt", "yuv420p", a.out],
                     stdin=subprocess.PIPE)
p.stdin.write(fr.tobytes()); p.stdin.close(); p.wait()
json.dump({"cid": cid, "in_training": IN_TRAIN, "labels": labels, "cols": cols, "H": int(H), "W": int(W), "gap": G, "top": TOP, "nseed_frames": NSEED,
           "frames": int(T)}, open(a.out + ".layout.json", "w"))
print("[vid] done", cid, "frames", T, "rc", p.returncode, a.out, flush=True)
