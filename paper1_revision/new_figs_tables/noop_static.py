#!/usr/bin/env python3
"""No-op test: % of the 32 no-op rollouts that are still by ORB (inliers between the first generated frame (ctx) and
the 6 s frame > 600). Same recipe, frame indices and context offsets as rebuttal/analysis/legit/newbase/newbase_stat_cpu.py
(its static_inl column); videos ~/stationary_evaluation/<model>_rNN.mp4. New baselines (lingbot2, matrixgame3, abot)
are read from grids/eval/out_newbaselines/stat_out/stat_cpu_<model>.csv. Writes noop_static.csv."""
import os, cv2, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; ST = os.path.expanduser('~/stationary_evaluation')
CO = Path.home() / 'ARRWM/grids/eval/out_newbaselines/stat_out'
OURS = ["16node", "4node", "pca8", "pca4", "pca2", "noatok", "noadaln", "nocritic"]
CTX = {**{m: 12 for m in OURS}, "astra": 4, "matrixgame": 1, "minwm": 13, "worldcam": 65, "yume": 1}
SIZE = (640, 352); orb = cv2.ORB_create(3000); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
gray = lambda f: cv2.cvtColor(cv2.resize(f, SIZE), cv2.COLOR_BGR2GRAY)
def frames_at(p, idxs):
    cap = cv2.VideoCapture(p); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); want = {i for i in idxs if 0 <= i < n}; got = {}; i = 0
    while want:
        ok, f = cap.read()
        if not ok: break
        if i in want: got[i] = gray(f); want.discard(i)
        i += 1
    cap.release(); return got
def meta(p):
    cap = cv2.VideoCapture(p); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 16; cap.release(); return n, fps
def inliers(a, b):
    ka, da = orb.detectAndCompute(a, None); kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8: return 0
    m = bf.match(da, db)
    if len(m) < 8: return 0
    src = np.float32([ka[x.queryIdx].pt for x in m]).reshape(-1, 1, 2); dst = np.float32([kb[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0); return int(mask.sum()) if mask is not None else 0
rows = []
for model, ctx in CTX.items():
    for sc in range(32):
        p = f"{ST}/{model}_r{sc:02d}.mp4"; n, fps = meta(p); e = min(n - 1, ctx + int(round(6.0 * fps)))
        g = frames_at(p, [ctx, e]); rows.append(dict(model=model, scene=sc, static_inl=inliers(g[ctx], g[e])))
d = pd.DataFrame(rows)
for m in ['lingbot2', 'matrixgame3', 'abot']:
    c = pd.read_csv(CO / f'stat_cpu_{m}.csv'); d = pd.concat([d, c[['model', 'scene', 'static_inl']]], ignore_index=True)
d['still'] = (d.static_inl > 600).astype(int); d.to_csv(HERE / 'noop_static.csv', index=False)
for m in ['pca8', 'minwm']:   # parity with the peer's stat_cpu files
    ref = pd.read_csv(CO / f'stat_cpu_{m}.csv').set_index('scene').static_inl
    mine = d[d.model == m].set_index('scene').static_inl
    print('parity', m, 'max |diff| inliers', int((mine - ref).abs().max()), 'still flags equal', ((mine > 600) == (ref > 600)).all())
print((d.groupby('model').still.mean() * 100).round(1).to_string(), d.groupby('model').size().unique())
