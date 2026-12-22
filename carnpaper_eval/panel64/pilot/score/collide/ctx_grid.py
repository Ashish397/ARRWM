"""All 12 generations of one context in a 4x3 grid, full 60 s at 8 fps, for checking collisions by eye.
Burn-in per tile: model, time, command. Red border + COLLISION from the detector's first collision second (pre-collapse only);
grey 'scorer: collapsed' tag from the scorer's first C segment. usage: ctx_grid.py <ctx> <out.mp4>"""
import sys, os, subprocess
S = "/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot/score"
sys.path.insert(0, S); sys.path.insert(0, os.path.dirname(S))
import cv2, numpy as np, pandas as pd, sched
from common import frames, LEAD
ctx, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(f"{S}/collide/collision_vs_collapse.csv"); d = d[d.ctx == ctx].set_index("model")
man = {l.split()[2]: l.split() for l in open(f"{S}/manifest_gen_full.tsv")}
ORDER = ["ours", "abl_gauss", "abl_notn", "abl_nocarn", "abl_mseode", "sana", "lingbot", "mg3", "dreamx", "minwm", "yume", "abot"]
NAME = {"ours": "OURS (full)", "abl_gauss": "abl Gaussian", "abl_notn": "abl no TN", "abl_nocarn": "abl no CARN", "abl_mseode": "abl MSE ODE",
        "sana": "SANA", "lingbot": "LingBot", "mg3": "MG3", "dreamx": "DreamX", "minwm": "minWM", "yume": "Yume", "abot": "ABot"}
FPS = 8.0; W, H = 320, 184; N = int(60 * FPS); COLS = 4
grid = np.zeros((N, H * 3, W * COLS, 3), np.uint8)
for j, m in enumerate(ORDER):
    r, c = divmod(j, COLS); g, k, n, p = man[f"{m}_{ctx}"]
    tc = d.loc[m, "t_coll"] if bool(d.loc[m, "pre"]) else np.inf; tcol = d.loc[m, "t_collapse"]; tcol = np.inf if pd.isna(tcol) else tcol
    for t, f in frames(p, LEAD[k], fps=FPS, max_s=60.0):
        i = int(round(t * FPS))
        if i >= N: break
        im = np.ascontiguousarray(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        cv2.rectangle(im, (0, 0), (W - 1, 18), (0, 0, 0), -1)
        cv2.putText(im, f"{NAME[m]}  {t:4.1f}s  {sched.cmd_at(ctx, t)}", (4, 13), 0, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        if t >= tcol:
            cv2.rectangle(im, (W - 132, H - 18), (W - 1, H - 1), (90, 90, 90), -1); cv2.putText(im, "scorer: collapsed", (W - 128, H - 5), 0, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        if t >= tc:
            cv2.rectangle(im, (0, 0), (W - 1, H - 1), (0, 0, 255), 3); cv2.putText(im, "COLLISION", (5, H - 6), 0, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
        grid[i, r * H:(r + 1) * H, c * W:(c + 1) * W] = im
tmp = out + ".raw.avi"; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W * COLS, H * 3))
for i in range(N): vw.write(grid[i])
vw.release()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-preset", "slow", "-crf", "30", "-pix_fmt", "yuv420p", out], check=True); os.remove(tmp)
print("GRID", ctx, out, flush=True)
