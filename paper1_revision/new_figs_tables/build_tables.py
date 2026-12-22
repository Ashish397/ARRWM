#!/usr/bin/env python3
"""Per-rollout master table + main-text tables under the rebuttal protocol.

Protocol (CANONICAL_NUMBERS.md, 2026-10-31): per-axis PCA sign test, ORB>600 stillness (counts as control failure),
one reference seat per model family (f_scene_v2, f_hf_v2), 240 feature-valid rollouts (contexts r11, r21 dropped).
Turn-matched: WorldCam, Astra, Matrix-Game 3.0 (original F/B rollouts + regenerated turn clips). Others: release settings.
Rollout sets come from rebuttal/analysis/turnmatch/build_matched.py. No-Critic: control only (one-seat quality never computed).
Writes master.csv, control_by_command.csv, quality.csv, legit_check.csv, noop.csv next to this script."""
from pathlib import Path
import numpy as np, pandas as pd
H = Path.home() / 'ARRWM'; HERE = Path(__file__).resolve().parent
g = {'__name__': 'bm'}; exec((H / 'rebuttal/analysis/turnmatch/build_matched.py').read_text().split("out = []")[0], g)
SETS, ok, assemble = g['SETS'], g['ok'], g['assemble']

MODELS = {  # key -> (display name, rollout set)
    'ours_pca8': ('Ours (Default)', SETS['ours_pca8']), 'ours_pca4': ('pca4', assemble('ours_pca4', False)),
    'ours_pca2': ('pca2', assemble('ours_pca2', False)), 'ours_16node': ('Batch64', SETS['ours_16node']),
    'ours_4node': ('Batch16', assemble('ours_4node', False)), 'ours_noatok': ('No Act Tok', assemble('ours_noatok', False)),
    'ours_noadaln': ('No AdaLN', assemble('ours_noadaln', False)),
    'minwm': ('minWM', SETS['minwm']), 'matrixgame3': ('Matrix-Game 3.0', SETS['matrixgame3 (matched)']),
    'yume': ('Yume-1.5', assemble('yume', False)), 'worldcam': ('WorldCam', SETS['worldcam (matched)']),
    'lingbot2': ('LingBot v2', SETS['lingbot2']), 'astra': ('Astra', SETS['astra (matched)']),
    'abot': ('ABot-World-0', assemble('abot', False)), 'matrixgame': ('Matrix-Game 2.0', assemble('matrixgame', False)),
}
DIRS = ['F', 'B', 'L', 'R', 'FL', 'FR', 'BL', 'BR']
rows = []
for k, (name, o) in MODELS.items():
    o = o.copy(); assert len(o) == 240, (k, len(o))
    st = o.static.astype(bool).values
    ax = np.array([not ok(d, a, b) for d, a, b in zip(o.dir, o.g0, o.g1)])
    f = pd.DataFrame(dict(model=k, name=name, scene=o.scene.values, dir=o.dir.values, g0=o.g0.values, g1=o.g1.values,
                          static=st, axis_fail=ax, f_ctrl=st | ax,
                          f_style=o.f_style.astype(bool).values, f_geom=o.f_geom.astype(bool).values,
                          f_reloc=o.f_scene_v2.astype(bool).values, f_conj=o.f_conj.astype(bool).values,
                          f_hf=o.f_hf_v2.astype(bool).values, matched=k in ('matrixgame3', 'worldcam', 'astra')))
    f['legit'] = ~(f.f_ctrl | f.f_style | f.f_geom | f.f_reloc | f.f_conj | f.f_hf)
    rows.append(f)
# No-Critic: control only
nc = pd.read_csv(H / 'grids/eval/out/nocritic_dir_ctrl.csv').merge(
    pd.read_csv(H / 'grids/eval/out/nocritic_per_rollout_flags.csv')[['scene', 'dir', 'feature_valid', 'static']], on='scene')
nc = nc[nc.feature_valid.astype(bool)]; assert len(nc) == 240, len(nc)
st = nc.static.astype(bool).values; ax = np.array([not ok(d, a, b) for d, a, b in zip(nc.dir, nc.z0, nc.z1)])
rows.append(pd.DataFrame(dict(model='ours_nocritic', name='No Critic', scene=nc.scene.values, dir=nc.dir.values, g0=nc.z0.values,
                              g1=nc.z1.values, static=st, axis_fail=ax, f_ctrl=st | ax, matched=False)))
M = pd.concat(rows, ignore_index=True); M.to_csv(HERE / 'master.csv', index=False)

pct = lambda s: round(100 * s.mean(), 1)
C = M.pivot_table(index='dir', columns='model', values='f_ctrl', aggfunc=lambda s: round(100 * s.mean()), sort=False).reindex(DIRS)
C.loc['All'] = M.groupby('model').f_ctrl.mean().mul(100).round(1)
C.to_csv(HERE / 'control_by_command.csv')
Q = M.dropna(subset=['legit']).groupby('model', sort=False)[['f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf', 'f_ctrl', 'legit']].mean().mul(100).round(1)
Q.to_csv(HERE / 'quality.csv')
CAN = {'ours_pca8': 57.1, 'minwm': 56.7, 'matrixgame3': 45.8, 'yume': 32.5, 'worldcam': 31.2, 'lingbot2': 22.1, 'astra': 14.6,
       'abot': 13.3, 'matrixgame': 2.1}
DIRC = {'ours_pca8': 98.8, 'minwm': 77.5, 'matrixgame3': 67.5, 'yume': 70.8, 'worldcam': 68.8, 'lingbot2': 86.2, 'astra': 50.8,
        'abot': 86.7, 'matrixgame': 90.8, 'ours_nocritic': 14.2}
L = pd.DataFrame({'legit': Q.legit, 'canonical_legit': pd.Series(CAN), 'direction': (100 - M.groupby('model').f_ctrl.mean() * 100).round(1),
                  'canonical_direction': pd.Series(DIRC)})
L.to_csv(HERE / 'legit_check.csv')
# no-op (stationary) failure: CoTracker-PCA magnitude >= 0.1 over 32 contexts
O = H / 'grids/eval'; s = pd.concat([pd.read_csv(O / 'out/stationary_cotracker_pca.csv'),
    pd.read_csv(O / 'out_newbaselines/isambard_out/stat/stationary_cotracker_pca.csv').query("model in ['lingbot2','matrixgame3']"),
    pd.read_csv(O / 'out_newbaselines/isambard_out/abot1g/stat/stationary_cotracker_pca.csv')])
s['fail'] = np.hypot(s.z0, s.z1) >= 0.1
N = s.groupby('model').agg(n=('fail', 'size'), noop_fail=('fail', lambda x: round(100 * x.mean(), 1))); N.to_csv(HERE / 'noop.csv')
pd.set_option('display.width', 250)
print(C.to_string()); print(); print(Q.to_string()); print(); print(L.to_string()); print(); print(N.to_string())
