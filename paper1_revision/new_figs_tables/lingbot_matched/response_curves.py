# LingBot v2 turn-matched copy (Dec-20) of ../response_curves.py; run from ../ (uses HERE = new_figs_tables)
#!/usr/bin/env python3
"""Cross-model response curves (fig:response_gain_all), same method as code_release/figures/response_curves_eval.py:
realised CoTracker-PCA readout (g0 throttle, g1 steering) against the 5 signed command levels the 8 standard
directions span (F/B = +-0.5, diagonals = +-0.354, sideways = 0), mean +- SEM over rollouts per level.
Data: motion.csv (240 feature-valid rollouts per model, 30 contexts; WorldCam, Astra, Matrix-Game 3.0 turn-matched;
LingBot v2, ABot, Yume, Matrix-Game 2.0, minWM at release settings; WorldPlay dropped).
Writes figs/response_curves/response_curves_eval_{throttle,steer}_v2.png."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parents[1]
M = 0.5; Dv = round(M / np.sqrt(2), 4)
CMD = {"F": (M, 0.0), "FR": (Dv, Dv), "R": (0.0, M), "BR": (-Dv, Dv),
       "B": (-M, 0.0), "BL": (-Dv, -Dv), "L": (0.0, -M), "FL": (Dv, -Dv)}
OURS = ['ours_pca8', 'ours_16node']
EXT = ['minwm', 'matrixgame3', 'yume', 'worldcam', 'lingbot2', 'astra', 'abot', 'matrixgame']
NAME = {'ours_pca8': 'Ours (Default)', 'ours_16node': 'Ours (Batch64)', 'minwm': 'minWM',
        'matrixgame3': 'Matrix-Game 3.0†', 'yume': 'Yume-1.5', 'worldcam': 'WorldCam†', 'lingbot2': 'LingBot v2†',
        'astra': 'Astra†', 'abot': 'ABot-World-0', 'matrixgame': 'Matrix-Game 2.0'}
STYLE = {'ours_pca8': ('#08306b', None), 'ours_16node': ('#2166ac', None),
         'minwm': ('#7f7f7f', 'o'), 'matrixgame3': ('#67000d', 'X'), 'yume': ('#e08214', '^'),
         'worldcam': ('#d6604d', 'D'), 'lingbot2': ('#1b7837', 'v'), 'astra': ('#c51b7d', 'P'),
         'abot': ('#762a83', 'h'), 'matrixgame': ('#b2182b', 's')}
df = pd.read_csv(HERE / 'lingbot_matched/motion_lingbot_matched.csv')
assert (df.groupby('model').size().loc[OURS + EXT] == 240).all()
df['c0'] = [CMD[d][0] for d in df['dir']]; df['c1'] = [CMD[d][1] for d in df['dir']]
rows = []
for fname, ccol, gcol in [('throttle', 'c0', 'g0'), ('steer', 'c1', 'g1')]:
    fig, ax = plt.subplots(figsize=(9, 7.5)); lo, hi = -0.62, 0.62
    ax.plot([lo, hi], [lo, hi], color='gray', ls=':', lw=1.5, label='gain = 1 (faithful)')
    ax.axhline(0, color='gray', lw=0.6); ax.axvline(0, color='gray', lw=0.6)
    for m in OURS + EXT:
        g = df[df.model == m].groupby(ccol)[gcol].agg(['mean', 'sem', 'size']).sort_index()
        for lvl, r in g.iterrows(): rows.append((fname, m, lvl, r['mean'], r['sem'], int(r['size'])))
        col, mk = STYLE[m]
        if m in OURS:
            ax.plot(g.index, g['mean'], color=col, lw=2.6, marker='o', ms=4, label=NAME[m])
        else:
            ax.plot(g.index, g['mean'], color=col, lw=1.4, marker=mk, ms=7, alpha=0.9, label=NAME[m])
        ax.fill_between(g.index, g['mean'] - g['sem'], g['mean'] + g['sem'], color=col, alpha=0.3, lw=0)
    ax.set_xlabel('commanded value'); ax.set_ylabel('teacher-read response (CoTracker→PCA)')
    ax.grid(alpha=0.3); ax.set_xlim(lo, hi)
    ax.legend(ncol=2, fontsize=12, loc='upper left')
    fig.tight_layout(); fig.savefig(HERE / f'lingbot_matched/figs/response_curves_eval_{fname}_v2.png', dpi=130); plt.close(fig)
pd.DataFrame(rows, columns=['panel', 'model', 'command', 'mean', 'sem', 'n']).to_csv(
    HERE / 'lingbot_matched/figs/response_curves_values.csv', index=False, float_format='%.4f')
print('wrote')
