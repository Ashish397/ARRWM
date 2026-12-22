"""Side-by-side clip of one shared collision: every model that the detector says collides in context <ctx>, segment <seg>.
Window: 6 s before the earliest hit to 4 s after the latest. Burn-in: model, time, command; red border + COLLISION from each
model's own detected first-collision second. usage: shared_clip.py <ctx> <seg> <out.mp4>"""
import sys, os, subprocess
sys.path.insert(0, "/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot/score"); sys.path.insert(0, "/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot")
import cv2, numpy as np, pandas as pd, sched
from common import frames, LEAD
ctx, seg, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
S = "/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot/score"
h = pd.read_csv(f"{S}/collide/hits_pre_collapse.csv"); h = h[(h.ctx == ctx) & (h.seg == seg)].sort_values("t_coll")
man = {l.split()[2]: l.split() for l in open(f"{S}/manifest_gen_full.tsv")}
t0, t1 = max(0, h.t_coll.min() - 6), min(60, h.t_coll.max() + 4); FPS = 8.0; W, H = 416, 240
NAME = {"ours": "OURS (full)", "abl_gauss": "Gaussian", "abl_notn": "no TN", "abl_nocarn": "no CARN", "abl_mseode": "MSE ODE"}
tiles = []
for _, r in h.iterrows():
    g, k, n, p = man[f"{r.model}_{ctx}"]; seq = []
    for t, f in frames(p, LEAD[k], fps=FPS, max_s=t1):
        if t < t0 - 1e-6: continue
        im = np.ascontiguousarray(cv2.resize(f, (W, H))[:, :, ::-1]); hit = t >= r.t_coll
        cv2.rectangle(im, (0, 0), (W - 1, 22), (0, 0, 0), -1)
        cv2.putText(im, f"{NAME.get(r.model, r.model)}  {t:4.1f}s  cmd {sched.cmd_at(ctx, t)}", (5, 16), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if hit:
            cv2.rectangle(im, (0, 0), (W - 1, H - 1), (0, 0, 255), 4); cv2.putText(im, "COLLISION", (5, H - 10), 0, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        seq.append(im)
    tiles.append(seq)
n = min(len(s) for s in tiles); cols = 2 if len(tiles) == 4 else len(tiles); rows = (len(tiles) + cols - 1) // cols
blank = np.zeros((H, W, 3), np.uint8); tmp = out + ".raw.avi"
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W * cols, H * rows))
for i in range(n):
    ims = [s[i] for s in tiles] + [blank] * (rows * cols - len(tiles))
    vw.write(np.vstack([np.hstack(ims[r * cols:(r + 1) * cols]) for r in range(rows)]))
vw.release()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", out], check=True); os.remove(tmp)
print(out, f"{t0:.0f}-{t1:.0f}s", len(tiles), "models", n, "frames")
