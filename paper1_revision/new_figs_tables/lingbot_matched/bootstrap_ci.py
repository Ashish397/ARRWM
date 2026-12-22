# LingBot v2 turn-matched copy (Dec-20) of ../bootstrap_ci.py
#!/usr/bin/env python3
"""Ours minus model legitimacy, context bootstrap (30 contexts, 20,000 reps, numpy default_rng(0)), from master.csv."""
from pathlib import Path
import numpy as np, pandas as pd
M = pd.read_csv(Path(__file__).resolve().parent / 'master_lingbot_matched.csv').dropna(subset=['legit'])
M['ctx'] = M.scene.str[:3]; P = M.pivot_table(index='ctx', columns='model', values='legit', aggfunc='mean')
rng = np.random.default_rng(0)
for m in ['minwm', 'matrixgame3', 'yume', 'worldcam', 'lingbot2', 'astra', 'abot', 'matrixgame']:
    d = (P.ours_pca8 - P[m]).values; idx = rng.integers(0, len(d), (20000, len(d))); bs = d[idx].mean(1)
    print(f'{m:12} {100*d.mean():+.1f} [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]')
