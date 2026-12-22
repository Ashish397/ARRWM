#!/usr/bin/env python3
"""3-chunk-entry | 1-chunk-entry side-by-side with the CARN cutoff overlaid (Dec-08).
Per generated chunk c (both rollouts present): D_c = ||x3_c - x1_c|| / ||x3_c|| on the raw latents -- exactly the training
gate's measure -- the ride's running minimum, the rise threshold (factor x running min of the EARLIER chunks), and where the
rise rule (and, for comparison, a fixed threshold) would cut CARN. A strip under the frames plots D over the whole rollout
with a moving marker; the text line shows the current chunk's values and CARN ON / CUT.
  python sep_overlay_video.py K3.pt K1.pt OUT.mp4 [--rise 1.5] [--fixed 0.6] [--ffmpeg ffmpeg]
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import cv2
import numpy as np
import torch
sys.path.insert(0, os.environ.get("ARRWM_ROOT", "/home/ashish/ARRWM"))
from utils.wan_wrapper import WanVAEWrapper  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("k3"); ap.add_argument("k1"); ap.add_argument("out")
ap.add_argument("--rise", type=float, default=1.5); ap.add_argument("--fixed", type=float, default=0.6)
ap.add_argument("--ffmpeg", default="ffmpeg"); ap.add_argument("--crf", type=int, default=26)
a = ap.parse_args()
r3 = torch.load(a.k3, map_location="cpu", weights_only=False); r1 = torch.load(a.k1, map_location="cpu", weights_only=False)
assert r3["context_id"] == r1["context_id"]
p3 = {int(p): i for i, p in enumerate(r3["positions"])}; p1 = {int(p): i for i, p in enumerate(r1["positions"])}
chunks = sorted(set(p3) & set(p1))
D, dmin_prev, thr, cut_rise, cut_fixed = {}, {}, {}, None, None
run_min = float("inf")
for c in chunks:
    x3 = r3["raw"][p3[c]].float(); x1 = r1["raw"][p1[c]].float()
    D[c] = float((x3 - x1).norm() / x3.norm())
    dmin_prev[c] = run_min; thr[c] = a.rise * run_min if np.isfinite(run_min) else float("inf")
    if cut_rise is None and np.isfinite(run_min) and D[c] >= thr[c]:
        cut_rise = c
    if cut_fixed is None and D[c] >= a.fixed:
        cut_fixed = c
    run_min = min(run_min, D[c])
print(json.dumps({"context": r3["context_id"], "D": {int(k): round(v, 4) for k, v in D.items()}, "cut_rise": cut_rise,
                  "cut_fixed": cut_fixed}), flush=True)

rows = {r["context_id"]: r for r in json.loads(Path(os.environ["ARRWM_BUNDLES"]).read_text())["rows"]}
wan = Path(os.environ.get("ARRWM_WAN", "/home/ashish/Wan2.1").rstrip("/"))
root = wan if (wan / "Wan2.1-T2V-1.3B").exists() else wan.parent
vae = WanVAEWrapper("Wan2.1-T2V-1.3B", model_root=root / "Wan2.1-T2V-1.3B").to("cuda", torch.bfloat16).eval()


def frames(rec):
    seed = torch.load(rows[rec["context_id"]]["bundle"], map_location="cpu", weights_only=False)["seed"].float()
    seed = seed.reshape(-1, *seed.shape[-3:])[:3 * int(rec["seed_chunks"])]
    lat = torch.cat([seed, rec["committed"].float().reshape(-1, *seed.shape[-3:])]).to("cuda", torch.bfloat16)
    vae.model.clear_cache(); outf = []
    with torch.no_grad():
        for c in range(lat.shape[0] // 3):
            px = vae.decode_to_pixel(lat[None, 3 * c:3 * c + 3], use_cache=True)[0]
            outf.append(((px.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    vae.model.clear_cache()
    return np.concatenate(outf), np.concatenate([np.full(len(o), c) for c, o in enumerate(outf)])


A, ca = frames(r3); B, cb = frames(r1)
T = min(len(A), len(B)); H, W = A.shape[1:3]
SH = 230                                                   # strip height
canvas_w = 2 * W + 6
cmin, cmax = chunks[0], chunks[-1]
dvals = [D[c] for c in chunks]; ymax = max(1.05, max(dvals) * 1.08); ymin = 0.0
X0, X1, Y0, Y1 = 70, canvas_w - 30, 25, SH - 40            # plot area in strip coords


def xy(c, d):
    x = X0 + (c - cmin) / max(1, cmax - cmin) * (X1 - X0)
    y = Y1 - (d - ymin) / (ymax - ymin) * (Y1 - Y0)
    return int(round(x)), int(round(y))


def base_strip():
    s = np.full((SH, canvas_w, 3), 255, np.uint8)
    for gy in (0.2, 0.4, 0.6, 0.8, 1.0):
        if gy <= ymax:
            _, y = xy(cmin, gy); cv2.line(s, (X0, y), (X1, y), (232, 232, 232), 1)
            cv2.putText(s, f"{gy:.1f}", (X0 - 45, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (102, 102, 102), 1, cv2.LINE_AA)
    for c in range(cmin, cmax + 1, 5):
        x, _ = xy(c, 0); cv2.putText(s, str(c), (x - 8, SH - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (102, 102, 102), 1, cv2.LINE_AA)
    cv2.putText(s, "chunk", (X1 - 50, SH - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (102, 102, 102), 1, cv2.LINE_AA)
    # fixed threshold (dotted grey) and rise threshold (step line, orange)
    _, yf = xy(cmin, a.fixed)
    for x in range(X0, X1, 10):
        cv2.line(s, (x, yf), (x + 4, yf), (150, 150, 150), 1)
    pts_thr = [xy(c, thr[c]) for c in chunks if np.isfinite(thr[c]) and thr[c] <= ymax]
    for p, q in zip(pts_thr[:-1], pts_thr[1:]):
        cv2.line(s, p, q, (48, 114, 244), 2, cv2.LINE_AA)       # BGR of #f47230
    pts = [xy(c, D[c]) for c in chunks]
    for p, q in zip(pts[:-1], pts[1:]):
        cv2.line(s, p, q, (224, 125, 37), 2, cv2.LINE_AA)       # BGR of #257de0
    if cut_rise is not None:
        x, _ = xy(cut_rise, 0); cv2.line(s, (x, Y0), (x, Y1), (25, 25, 25), 2)
        cv2.putText(s, f"rise-rule cut: chunk {cut_rise}", (x + 6, Y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
    if cut_fixed is not None:
        x, _ = xy(cut_fixed, 0)
        for y in range(Y0, Y1, 8):
            cv2.line(s, (x, y), (x, y + 4), (150, 150, 150), 2)
    cv2.putText(s, "D (blue)   rise threshold = %.1f x running min (orange)   fixed %.1f (grey dots)" % (a.rise, a.fixed),
                (X0, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1, cv2.LINE_AA)
    return s


STRIP = base_strip()
gap = np.full((H, 6, 3), 255, np.uint8)


def label(img, text, x, y, scale=0.65):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + bl + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


out_frames = []
p = subprocess.Popen([a.ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{canvas_w}x{H + SH}",
                      "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", str(a.crf), "-preset", "slow", "-pix_fmt", "yuv420p",
                      a.out], stdin=subprocess.PIPE)
for t in range(T):
    top = np.concatenate([A[t], gap, B[t]], axis=1).copy()
    c = int(ca[t])
    label(top, "3 real chunks in", 10, 28); label(top, "1 real chunk in", W + 16, 28)
    s = STRIP.copy()
    if c in D:
        x, y = xy(c, D[c]); cv2.circle(s, (x, y), 7, (224, 125, 37), -1); cv2.circle(s, (x, y), 7, (255, 255, 255), 2)
        state = "CARN CUT" if (cut_rise is not None and c >= cut_rise) else "CARN ON"
        mn = dmin_prev[c]
        txt = f"t={t / 16:5.2f}s  chunk {c}  D={D[c]:.3f}  running min={'-' if not np.isfinite(mn) else f'{mn:.3f}'}  " \
              f"threshold={'-' if not np.isfinite(thr[c]) else f'{thr[c]:.3f}'}  {state}"
    else:
        txt = f"t={t / 16:5.2f}s  chunk {c}  (real seed / not yet generated by both)"
    label(top, txt, 10, H - 14, 0.62)
    p.stdin.write(np.concatenate([top, cv2.cvtColor(s, cv2.COLOR_BGR2RGB)], axis=0).tobytes())
p.stdin.close(); p.wait()
print("[ovl] done", r3["context_id"], "frames", T, "rc", p.returncode, a.out, flush=True)
