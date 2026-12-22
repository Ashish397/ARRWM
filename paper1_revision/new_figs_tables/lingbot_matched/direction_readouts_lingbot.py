#!/usr/bin/env python3
"""Direction pass (%) under CoTracker-PCA, Farneback flow and Pi3X pose for LingBot v2, release vs Dec-19 turn-matched
(L 0.6, R 1.2 deg/frame), same rules as ../branchA/direction_by_readout_left.py (ok() and near-static ORB>600 from
build_left.py; pose rows without a valid estimate excluded unless near-static). F/B rollouts are the release ones."""
from pathlib import Path
import numpy as np, pandas as pd
AN = Path.home() / 'ARRWM/rebuttal/analysis'; HERE = Path(__file__).resolve().parent; LB = AN / 'turnmatch/lingbot_dec19'
src = (AN / 'turnmatch/build_left.py').read_text().split("show = [")[0].replace("__file__", repr(str(AN / 'turnmatch/build_left.py')))
g = {'__name__': 'bl'}; exec(src, g); SETS, ok = g['SETS'], g['ok']
po = pd.read_csv(AN / 'pose/pose_panelA_combined.csv'); po['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(po.window, po.dir)]
po = po[po.model == 'lingbot2'][['scene', 'status_pi3x', 'obey_pi3x']]
rel = SETS['lingbot2'].copy().merge(po, on='scene', how='left')
M = pd.read_csv(HERE / 'master_lingbot_matched.csv'); m = M[M.model == 'lingbot2'][['scene', 'dir', 'g0', 'g1', 'static']]
fl = pd.read_csv(LB / 'score/shard_all/flow.csv'); fl['scene'] = [f'r{w:02d}_{d}' for w, d in zip(fl.window, fl.dir)]
pl = pd.read_csv(LB / 'pose_full.csv'); pl = pl[pl.model == 'tml_lingbot2']; pl['scene'] = [f'r{w:02d}_{d}' for w, d in zip(pl.window, pl.dir)]
pl = pl.rename(columns={'status': 'status_pi3x', 'obey': 'obey_pi3x'})[['scene', 'status_pi3x', 'obey_pi3x']]
turn = ~m.scene.str.endswith(('_F', '_B'))
a = m[~turn].merge(rel[['scene', 'div_mean', 'yaw_mean', 'status_pi3x', 'obey_pi3x']], on='scene', how='left')
b = m[turn].merge(fl[['scene', 'div_mean', 'yaw_mean']].drop_duplicates('scene'), on='scene', how='left').merge(pl.drop_duplicates('scene'), on='scene', how='left')
mat = pd.concat([a, b], ignore_index=True)
rows = []
for name, o in [('lingbot2 (release)', rel), ('lingbot2 (turn-matched)', mat)]:
    st = o.static.astype(str).eq('True').values | (o.static.astype(str) == '1').values
    pf = np.array([not ok(d, x, y) for d, x, y in zip(o.dir, o.g0, o.g1)]); ff = np.array([not ok(d, x, y) for d, x, y in zip(o.dir, o.div_mean, o.yaw_mean)])
    rp = st | (o.status_pi3x == 'ok').values
    rows.append(dict(model=name, n=len(o), pca=round(100 * (~(st | pf)).mean(), 1), flow=round(100 * (~(st | ff)).mean(), 1),
                     pose=round(100 * (~(st | (o.obey_pi3x != 1).values))[rp].mean(), 1), pose_n=int(rp.sum()), near_static=int(st.sum()),
                     missing_flow=int(o.div_mean.isna().sum()), missing_pose_row=int(o.status_pi3x.isna().sum())))
T = pd.DataFrame(rows); T.to_csv(HERE / 'direction_readouts_lingbot.csv', index=False); print(T.to_string(index=False))
# backward-containing rollouts with negative realised throttle (PCA g0 < 0)
for name, o in [('release', rel), ('turn-matched', mat)]:
    bk = o[o.dir.isin(['B', 'BL', 'BR'])]; print(name, 'backward-containing g0<0:', int((bk.g0 < 0).sum()), '/', len(bk))
