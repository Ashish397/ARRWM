#!/usr/bin/env python3
"""WorldCam with left-recalibrated L/FL/BL (WC_STEPR 0.30), 2026-12-09: every paper value that depends on the swap.
Each quantity is computed for the old matched set too, as a check against the numbers the paper already reports."""
from pathlib import Path
import numpy as np, pandas as pd
AN = Path.home() / 'ARRWM/rebuttal/analysis'; NF = Path(__file__).resolve().parents[1]
src = (AN / 'turnmatch/build_left.py').read_text().split("show = [")[0].replace("__file__", repr(str(AN / 'turnmatch/build_left.py')))
g = {'__name__': 'bl'}; exec(src, g); SETS, ok, MT = g['SETS'], g['ok'], g['MT']
po = pd.read_csv(AN / 'pose/pose_panelA_combined.csv'); po['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(po.window, po.dir)]
def pose(fn, pre):
    p = pd.read_csv(MT / fn); p['model'] = p.model.str.replace(pre, '', regex=False)
    p['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(p.window, p.dir)]
    return p.rename(columns={'status': 'status_pi3x', 'obey': 'obey_pi3x'})[['model', 'scene', 'status_pi3x', 'obey_pi3x']]
pm, pl = pose('pose_matched.csv', 'tm_'), pose('pose_left.csv', 'tml_')
M = pd.read_csv(NF / 'master.csv'); w = M[M.model == 'worldcam']
T = lambda s: s.astype(str).eq('True')
print('Table 3 row (master):', {c: round(100 * T(w[c]).mean(), 1) for c in ['f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf', 'f_ctrl', 'legit']})
print('Table 2 column, control failure % by command:', (100 * T(w.f_ctrl).groupby(w.dir).mean()).round(0).astype(int).to_dict())
print('near-static:', int(T(w.static).sum()))
for name in ['worldcam (matched)', 'worldcam (matched, left re-cal)']:
    o = SETS[name].copy(); turn = ~o.scene.str.endswith(('_F', '_B')); L = o.dir.isin(['L', 'FL', 'BL'])
    parts = [o[~turn].merge(po[po.model == 'worldcam'][['scene', 'status_pi3x', 'obey_pi3x']], on='scene', how='left')]
    if 'left' in name:
        parts += [o[turn & ~L].merge(pm[pm.model == 'worldcam'].drop(columns='model'), on='scene', how='left'),
                  o[turn & L].merge(pl[pl.model == 'worldcam'].drop(columns='model'), on='scene', how='left')]
    else:
        parts += [o[turn].merge(pm[pm.model == 'worldcam'].drop(columns='model'), on='scene', how='left')]
    o = pd.concat(parts); st = o.static.astype(bool).values
    pf = np.array([not ok(d, a, b) for d, a, b in zip(o.dir, o.g0, o.g1)])
    ff = np.array([not ok(d, a, b) for d, a, b in zip(o.dir, o.div_mean, o.yaw_mean)])
    nf = np.array([not ok(d, a, b) for d, a, b in zip(o.dir, o.n0, o.n1)])
    rp = st | (o.status_pi3x == 'ok').values
    yaw = o.loc[o.scene.str.contains('_(?:L|R|FL|FR|BL|BR)$'), 'yaw'].abs()
    print(f'{name}: n={len(o)} pca {100*(~(st|pf)).mean():.1f} flow {100*(~(st|ff)).mean():.1f} '
          f'pose {100*(~(st|(o.obey_pi3x != 1).values))[rp].mean():.1f} (n {rp.sum()}) | ctrl fail PCA {100*(st|pf).mean():.1f} '
          f'normalised {100*(st|nf).mean():.1f} (missing n0 {o.n0.isna().sum()}) | median |yaw| six turning cmds {yaw.median():.0f} (n {yaw.notna().sum()})')
