#!/usr/bin/env python3
"""Swap the left-recalibrated L/FL/BL rollouts of Astra (yaw x0.85) and Matrix-Game 3.0 (mouse 0.040) into master.csv
(peer confirmed final 2026-12-09). Sets come from rebuttal/analysis/turnmatch/build_left.py; flags are built exactly as in
build_tables.py. Non-left rows must equal the existing master rows. New clips were scored with the released code (branch A)."""
from pathlib import Path
import numpy as np, pandas as pd
TM = Path.home() / 'ARRWM/rebuttal/analysis/turnmatch'; HERE = Path(__file__).resolve().parent.parent
src = (TM / 'build_left.py').read_text().split("show = [")[0].replace("__file__", repr(str(TM / 'build_left.py')))
g = {'__name__': 'left'}; exec(src, g); SETS, ok = g['SETS'], g['ok']
M = pd.read_csv(HERE / 'master.csv'); out = []
NAME = {'astra': 'Astra', 'matrixgame3': 'Matrix-Game 3.0'}
for k in ['astra', 'matrixgame3']:
    o = SETS[f'{k} (matched, left re-cal)'].copy(); assert len(o) == 240
    st = o.static.astype(bool).values; ax = np.array([not ok(d, a, b) for d, a, b in zip(o.dir, o.g0, o.g1)])
    f = pd.DataFrame(dict(model=k, name=NAME[k], scene=o.scene.values, dir=o.dir.values, g0=o.g0.values, g1=o.g1.values,
                          static=st, axis_fail=ax, f_ctrl=st | ax, f_style=o.f_style.astype(bool).values,
                          f_geom=o.f_geom.astype(bool).values, f_reloc=o.f_scene_v2.astype(bool).values,
                          f_conj=o.f_conj.astype(bool).values, f_hf=o.f_hf_v2.astype(bool).values, matched=True))
    f['legit'] = ~(f.f_ctrl | f.f_style | f.f_geom | f.f_reloc | f.f_conj | f.f_hf)
    old = M[M.model == k].set_index('scene'); new = f.set_index('scene').loc[old.index]
    keep = ~old.dir.isin(['L', 'FL', 'BL'])
    for c in ['f_ctrl', 'f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf', 'legit']:
        assert (old.loc[keep, c].astype(str) == new.loc[keep, c].astype(str)).all(), (k, c)
    print(f'{k}: non-left rows identical; joint {100*old.legit.astype(str).eq("True").mean():.1f} -> {100*new.legit.mean():.1f}, '
          f'control fail {100*old.f_ctrl.astype(str).eq("True").mean():.1f} -> {100*new.f_ctrl.mean():.1f}')
    out.append(new.reset_index()[M.columns])
M = pd.concat([M[~M.model.isin(['astra', 'matrixgame3'])]] + out, ignore_index=True)
M.to_csv(HERE / 'master.csv', index=False); print('master.csv updated')
