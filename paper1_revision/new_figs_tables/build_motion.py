#!/usr/bin/env python3
"""Per-rollout CoTracker-PCA components g0..g7 for every model in master.csv (240 rollouts each), for the wedge figures.
Originals: code_release/evaluation/quality/reference/headtohead_*.csv (submitted models) and the new-baseline h2h files
(grids/eval/out_newbaselines/isambard_out/{main1g,abot1g}). Turn-matched WorldCam, Astra, Matrix-Game 3.0: original F/B
rollouts + regenerated turn clips (rebuttal/analysis/turnmatch/matched/score/<model>/.../h2h.csv); Astra and MG3 L/FL/BL from
the left-recalibrated clips (matched/score_left/<model>/shard_*/h2h.csv).
Checks g0/g1 against master.csv and writes motion.csv."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
H = Path.home() / 'ARRWM'; HERE = Path(__file__).resolve().parent
G = [f'g{i}' for i in range(8)]
ref = pd.concat([pd.read_csv(f) for f in glob.glob(str(H / 'code_release/evaluation/quality/reference/headtohead_*.csv'))])
ref['model'] = ref.model.replace({'pca8_8node': 'ours_pca8', 'pca4': 'ours_pca4', 'pca2': 'ours_pca2', '16node': 'ours_16node',
                                  '4node': 'ours_4node', 'noatok': 'ours_noatok', 'noadaln': 'ours_noadaln'})
nb = pd.concat([pd.read_csv(f) for f in glob.glob(str(H / 'grids/eval/out_newbaselines/isambard_out/*/h2h_*_s*.csv'))])
nb = nb[nb.model.isin(['lingbot2', 'matrixgame3', 'abot'])]
O = pd.concat([ref, nb], ignore_index=True); O['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(O.window, O.dir)]
MT = H / 'rebuttal/analysis/turnmatch/matched/score'
tm = []
for m in ['worldcam', 'astra', 'matrixgame3']:
    t = pd.concat([pd.read_csv(f) for f in glob.glob(str(MT / m / '**/h2h.csv'), recursive=True) if Path(f).stat().st_size > 0])
    t['model'] = m; t['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(t.window, t.dir)]
    tm.append(t.drop_duplicates('scene'))
TM = pd.concat(tm, ignore_index=True)
# left-recalibrated L/FL/BL clips for Astra (x0.85), Matrix-Game 3.0 (0.040) and WorldCam (0.30), 2026-12-09 (turnmatch/build_left.py)
for m in ['astra', 'matrixgame3', 'worldcam']:
    t = pd.concat([pd.read_csv(f) for f in glob.glob(str(MT.parent / 'score_left' / m / 'shard_*' / 'h2h.csv')) if Path(f).stat().st_size > 0])
    t['model'] = m; t['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(t.window, t.dir)]; t = t.drop_duplicates('scene')
    TM = pd.concat([TM[~((TM.model == m) & TM.scene.isin(t.scene))], t], ignore_index=True)
M = pd.read_csv(HERE / 'master.csv')
out = []
for k, f in M.groupby('model', sort=False):
    if k == 'ours_nocritic': continue
    src = O[O.model == k].drop_duplicates('scene').set_index('scene')
    if f.matched.iloc[0]:
        turn = TM[TM.model == k].set_index('scene'); src = pd.concat([src[src.index.str.endswith(('_F', '_B'))], turn])
    x = f[['model', 'name', 'scene', 'dir', 'matched', 'g0', 'g1']].merge(src[G].add_prefix('m_'), left_on='scene', right_index=True, how='left')
    assert x.m_g0.notna().all(), (k, x.m_g0.isna().sum())
    err = max((x.g0 - x.m_g0).abs().max(), (x.g1 - x.m_g1).abs().max())
    print(f'{k:14} n={len(x)} max|g0,g1 diff vs master|={err:.2g}')
    out.append(x.drop(columns=['g0', 'g1']).rename(columns={f'm_{g}': g for g in G}))
pd.concat(out).to_csv(HERE / 'motion.csv', index=False)
