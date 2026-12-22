#!/usr/bin/env python3
"""Index of the scored rollouts for the human direction study: the 240 feature-valid scenes per model (master.csv),
the local file holding each command, context frames to drop, and generated length.
Local minWM files have lateral labels swapped (file R holds the L rollout; make_list.py MINWM_SWAP); checked here
with Farneback yaw (flow_panelA.csv: positive yaw = right turn)."""
from pathlib import Path
import cv2, pandas as pd
H = Path.home() / 'ARRWM'; HERE = Path(__file__).resolve().parent
SWAP = {'L': 'R', 'R': 'L', 'FL': 'FR', 'FR': 'FL', 'BL': 'BR', 'BR': 'BL'}
CTX = {'ours_pca8': 12, 'ours_nocritic': 12, 'minwm': 13, 'yume': 1}
def path(m, w, d):
    if m == 'ours_nocritic': return H / f'grids/eval/tiles_nocritic/r{w:02d}_{d}__nocritic.mp4'
    if m == 'ours_pca8':
        for sub in ('tiles_new', 'tiles'):
            p = H / f'grids/eval/{sub}/r{w:02d}_{d}__pca8.mp4'
            if p.exists(): return p
    fd = SWAP.get(d, d) if m == 'minwm' else d
    return H / f'grids/baselines/A_{m}/{m}_r{w:02d}_{fd}.mp4'
M = pd.read_csv(H / 'paper1_revision/new_figs_tables/master.csv')
rows = []
for m in CTX:
    for s in M[M.model == m].scene:
        w, d = int(s[1:3]), s.split('_')[1]; p = path(m, w, d); assert p.exists(), p
        n = int(cv2.VideoCapture(str(p)).get(cv2.CAP_PROP_FRAME_COUNT))
        rows.append(dict(model=m, scene=s, cmd=d, path=str(p), ctx=CTX[m], n_gen=n - CTX[m]))
X = pd.DataFrame(rows); X.to_csv(HERE / 'clip_index.csv', index=False)
print(X.groupby('model').agg(n=('scene', 'size'), gen_min=('n_gen', 'min'), gen_max=('n_gen', 'max')).to_string())
f = pd.read_csv(H / 'rebuttal/analysis/flow/flow_panelA.csv'); f = f[f.model == 'minwm']
f['cmd_true'] = f.dir.map(lambda d: SWAP.get(d, d))   # file label -> command it holds
yaw = f.groupby('cmd_true').yaw_mean.median()
print('minWM median yaw by true command (right should be +):', yaw.round(3).to_dict())
assert all(yaw[d] > 0 for d in ('R', 'FR', 'BR')) and all(yaw[d] < 0 for d in ('L', 'FL', 'BL'))
