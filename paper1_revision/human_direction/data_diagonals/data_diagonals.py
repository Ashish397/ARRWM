#!/usr/bin/env python3
"""Forward-plus-turn motion in real FrodoBots footage (62 App. B clips, 6,200 chunks of 0.6 s, CoTracker-PCA per chunk,
rebuttal/analysis/flow/clip_vs_command_chunks_62.csv). (1) share of footage by motion type (|readout| > 0.1);
(2) how often the three App. B labellers marked a turn, by PCA turn size, while moving forward vs turning on the spot;
(3) gyroscope agreement on turn direction and median |gyro| by the same bins (gyro sign is opposite to pca_yaw)."""
from pathlib import Path
import numpy as np, pandas as pd
H = Path.home() / 'ARRWM'; HL = H / 'rebuttal/human_labels'; HERE = Path(__file__).resolve().parent
c = pd.read_csv(H / 'rebuttal/analysis/flow/clip_vs_command_chunks_62.csv'); TH = 0.1; f, y = c.pca_fwd, c.pca_yaw
c['type'] = np.select([(f > TH) & (y.abs() <= TH), (f > TH) & (y.abs() > TH), (f.abs() <= TH) & (y.abs() > TH),
                       (f < -TH) & (y.abs() <= TH), (f < -TH) & (y.abs() > TH)],
                      ['forward only', 'forward + turn', 'turn only', 'backward only', 'backward + turn'], 'still')
T = c.groupby('type').agg(chunks=('j', 'size'), median_abs_turn=('pca_yaw', lambda s: s.abs().median()))
T['share_pct'] = (100 * T.chunks / len(c)).round(1); T.round(3).to_csv(HERE / 'motion_types.csv')
import os, sys; cwd = os.getcwd(); os.chdir(HL); sys.path.insert(0, str(HL))
g = {'__file__': str(HL / 'labellers_abc.py'), '__name__': 'x'}; exec(open(HL / 'labellers_abc.py').read().split('def kappa')[0], g); os.chdir(cwd)
L3 = pd.concat([g['L']['A'], g['L']['B'], g['L']['C']]).merge(c[['clip', 'j', 'pca_fwd', 'pca_yaw', 'gyro']], on=['clip', 'j'])
bins = [0, 0.1, 0.2, 0.35, 0.5, 0.7, 5]; rows = []
for name, d in (('moving forward', lambda x: x.pca_fwd > TH), ('turning on the spot', lambda x: x.pca_fwd.abs() <= TH)):
    x = L3[d(L3)].assign(b=lambda x: pd.cut(x.pca_yaw.abs(), bins, right=False))
    z = c[d(c)].dropna(subset=['gyro']).assign(b=lambda x: pd.cut(x.pca_yaw.abs(), bins, right=False))
    for b, xx in x.groupby('b', observed=True):
        zz = z[z.b == b]
        rows.append(dict(motion=name, turn_size=str(b), label_chunks=len(xx), people_marked_turn_pct=round(100 * (xx.yaw != 0).mean()),
                         gyro_chunks=len(zz), gyro_agrees_pct=round(100 * np.mean(np.sign(zz.gyro) == -np.sign(zz.pca_yaw))),
                         median_abs_gyro=round(zz.gyro.abs().median(), 1)))
R = pd.DataFrame(rows); R.to_csv(HERE / 'turn_visibility.csv', index=False)
print(T.round(3).to_string()); print(); print(R.to_string(index=False))
