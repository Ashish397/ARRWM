#!/usr/bin/env python3
"""rebuttal/analysis/control_matched/direction_by_readout_matched.py with the left-recalibrated Astra / Matrix-Game 3.0
L, FL, BL clips (turnmatch/build_left.py; Pi3X from turnmatch/matched/pose_left.csv). Same rules. Output here."""
from pathlib import Path
import numpy as np, pandas as pd
AN = Path.home() / 'ARRWM/rebuttal/analysis'; HERE = Path(__file__).resolve().parent
src = (AN / 'turnmatch/build_left.py').read_text().split("show = [")[0].replace("__file__", repr(str(AN / 'turnmatch/build_left.py')))
g = {'__name__': 'bl'}; exec(src, g); SETS, ok, MT = g['SETS'], g['ok'], g['MT']
po = pd.read_csv(AN / 'pose/pose_panelA_combined.csv'); po['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(po.window, po.dir)]
po = po[['model', 'scene', 'status_pi3x', 'obey_pi3x']]
def pose(fn, pre):
    p = pd.read_csv(MT / fn); p['model'] = p.model.str.replace(pre, '', regex=False)
    p['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(p.window, p.dir)]
    return p.rename(columns={'status': 'status_pi3x', 'obey': 'obey_pi3x'})[['model', 'scene', 'status_pi3x', 'obey_pi3x']]
pm, pl = pose('pose_matched.csv', 'tm_'), pose('pose_left.csv', 'tml_')
rows = []
for name in ['ours_pca8', 'astra (matched)', 'astra (matched, left re-cal)', 'matrixgame3 (matched)', 'matrixgame3 (matched, left re-cal)']:
    o = SETS[name].copy(); base = name.split(' ')[0]; left = 'left re-cal' in name
    if 'matched' in name:
        turn = ~o.scene.str.endswith(('_F', '_B')); L = o.dir.isin(['L', 'FL', 'BL'])
        pmm = pm[pm.model == base].drop(columns='model'); pll = pl[pl.model == base].drop(columns='model')
        parts = [o[~turn].merge(po[po.model == base].drop(columns='model'), on='scene', how='left')]
        if left: parts += [o[turn & ~L].merge(pmm, on='scene', how='left'), o[turn & L].merge(pll, on='scene', how='left')]
        else: parts += [o[turn].merge(pmm, on='scene', how='left')]
        o = pd.concat(parts)
    else:
        o = o.merge(po[po.model == base].drop(columns='model'), on='scene', how='left')
    st = o.static.astype(bool).values
    pca_fail = np.array([not ok(d, a, b) for d, a, b in zip(o.dir, o.g0, o.g1)])
    flow_fail = np.array([not ok(d, a, b) for d, a, b in zip(o.dir, o.div_mean, o.yaw_mean)])
    read_pose = st | (o.status_pi3x == 'ok').values
    rows.append(dict(model=name, n=len(o), pca=round(100 * (~(st | pca_fail)).mean(), 1), flow=round(100 * (~(st | flow_fail)).mean(), 1),
                     pose=round(100 * (~(st | (o.obey_pi3x != 1).values))[read_pose].mean(), 1), pose_n=int(read_pose.sum()),
                     near_static=int(st.sum()), missing_flow=int(o.div_mean.isna().sum()), missing_pose_row=int(o.status_pi3x.isna().sum())))
T = pd.DataFrame(rows); T.to_csv(HERE / 'direction_by_readout_left.csv', index=False); print(T.to_string(index=False))
