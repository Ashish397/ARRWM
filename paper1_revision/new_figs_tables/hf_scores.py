#!/usr/bin/env python3
"""Per-rollout HF score B. Externals and Default: B = median d_blur over {6 original externals, ours_pca8} for the scene
minus the rollout's d_blur. Ablations (sole-seat rule, 2026-12-09): median over {6 original externals, the variant itself}, from
ablation_soleseat.csv; flagged when B > 150. d_blur: fleet_hf.csv (submitted models), new_baselines_flags.csv
(LingBot v2, MG3, ABot), turn-matched clips (turnmatch score cpu_chunk), nocritic_final_eval.csv. Checks B>150 == master
f_hf for every model; writes hf_scores.csv, hf_table.csv and figs/hf_fleet_distribution.png."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
H = Path.home() / 'ARRWM'; HERE = Path(__file__).resolve().parent; O = H / 'grids/eval/out'
EXT = ['astra', 'matrixgame', 'minwm', 'worldcam', 'worldplay', 'yume']
hf = pd.read_csv(O / 'fleet_hf.csv'); D = hf.pivot(index='scene', columns='model', values='d_blur'); med7 = D[EXT + ['ours_pca8']].median(axis=1)
db = hf[['model', 'scene', 'd_blur']]
nb = pd.read_csv(H / 'rebuttal/analysis/legit/new_baselines_flags.csv')[['model', 'scene', 'd_blur']]
MT = H / 'rebuttal/analysis/turnmatch/matched/score'; tm = []
for m in ['worldcam', 'astra', 'matrixgame3']:
    c = pd.concat([pd.read_csv(f) for f in glob.glob(str(MT / m / '**/cpu_chunk_*.csv'), recursive=True) if Path(f).stat().st_size > 0])
    c['model'] = m; tm.append(c[['model', 'scene', 'd_blur']].drop_duplicates('scene'))
tm = pd.concat(tm); tm['turn'] = True
nc = pd.read_csv(O / 'nocritic_final_eval.csv')[['scene', 'd_blur']].assign(model='ours_nocritic')
M = pd.read_csv(HERE / 'master.csv'); NC = pd.read_csv(HERE / 'nocritic_oneseat.csv'); AS = pd.read_csv(HERE / 'ablation_soleseat.csv')
out = []
for k, f in M.groupby('model', sort=False):
    src = pd.concat([db, nb, nc]); src = src[src.model == k].drop_duplicates('scene').set_index('scene').d_blur
    if f.matched.iloc[0]:
        t = tm[tm.model == k].set_index('scene').d_blur; turn = ~f.scene.str.endswith(('_F', '_B'))
        d = np.where(turn, f.scene.map(t), f.scene.map(src))
    else:
        d = f.scene.map(src).values
    B = f.scene.map(med7).values - d
    ref = (NC.set_index('scene').f_hf.reindex(f.scene).values if k == 'ours_nocritic' else f.f_hf.values).astype(bool)
    if k.startswith('ours_') and k != 'ours_pca8':   # ablations: sole-seat rule (ablation_soleseat.py), median over {6 ext, itself}
        a = AS[AS.model == k].set_index('scene').reindex(f.scene)
        B, ref = a.B.values, a.f_hf.values.astype(bool)
    print(f'{k:14} n={len(f)} nan={np.isnan(B).sum()} agree(B>150, f_hf)={((B > 150) == ref).mean():.3f}')
    out.append(pd.DataFrame(dict(model=k, scene=f.scene.values, B=B)))
S = pd.concat(out); S.to_csv(HERE / 'hf_scores.csv', index=False)
T = S.groupby('model', sort=False).B.agg(median='median', pct=lambda b: 100 * (b > 150).mean(), n=lambda b: int((b > 150).sum()))
T.to_csv(HERE / 'hf_table.csv'); print(T.round(1).to_string())
# ridgeline (hf_fleet_distribution.py style), Default + Batch64 + eight baselines
DISPLAY = {'ours_pca8': 'Default', 'ours_16node': 'Batch64', 'minwm': 'minWM', 'matrixgame3': 'Matrix-Game 3.0†',
           'yume': 'Yume-1.5', 'worldcam': 'WorldCam†', 'lingbot2': 'LingBot v2', 'astra': 'Astra†',
           'abot': 'ABot-World-0', 'matrixgame': 'Matrix-Game 2.0'}
d = S[S.model.isin(DISPLAY)]
LO, HI = -500, 600; order = d.groupby('model').B.median().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(7.5, 8.6)); xs = np.linspace(LO, HI, 320)
for i, v in enumerate(order):
    b = d[d.model == v].B.values; h, e = np.histogram(b, bins=40, range=(LO, HI), density=True)
    y = np.interp(xs, (e[:-1] + e[1:]) / 2, h); y = y / (y.max() + 1e-9) * 1.7
    col = '#55A868' if v.startswith('ours_') else '#4C72B0'
    ax.fill_between(xs, i, i + y, color=col, alpha=0.55, lw=0.8, edgecolor='k', zorder=i)
    ax.plot([np.median(b)], [i], '|', color='k', ms=11, mew=1.5, zorder=100)
ax.axvline(0, color='gray', ls='--', lw=0.8); ax.axvline(150, color='#b2182b', ls=':', lw=1.1)
ax.text(150, len(order) - 0.3, r'$\mathcal{B}>150$', color='#b2182b', fontsize=8, ha='left', va='center')
ax.set_yticks(range(len(order))); ax.set_yticklabels([DISPLAY[v] for v in order]); ax.set_xlim(LO, HI)
ax.set_xlabel(r'HF degradation  $\mathcal{B}$  (reference-relative sharpness loss; higher = more degraded)')
ax.legend(handles=[Patch(fc='#55A868', alpha=.55, ec='k', label='Ours'), Patch(fc='#4C72B0', alpha=.55, ec='k', label='External baselines')],
          loc='upper left', fontsize=8, frameon=False)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(HERE / 'figs/hf_fleet_distribution.png', dpi=120, bbox_inches='tight'); print('wrote fig', len(d))
# ablation ridgeline (hf_distribution.py style), all 240 rollouts
AD = {'ours_pca8': 'Default', 'ours_pca4': 'pca4', 'ours_pca2': 'pca2', 'ours_16node': 'Batch64', 'ours_4node': 'Batch16',
      'ours_noatok': 'No Action Tokens', 'ours_noadaln': 'No AdaLN', 'ours_nocritic': 'No Critic'}
d = S[S.model.isin(AD)]; LO, HI = -400, 500; order = d.groupby('model').B.median().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(7.5, 5.5)); xs = np.linspace(LO, HI, 300)
for i, v in enumerate(order):
    b = d[d.model == v].B.values; h, e = np.histogram(b, bins=30, range=(LO, HI), density=True)
    y = np.interp(xs, (e[:-1] + e[1:]) / 2, h); y = y / (y.max() + 1e-9) * 1.7
    ax.fill_between(xs, i, i + y, color='#55A868', alpha=0.55, lw=0.8, edgecolor='k', zorder=i)
    ax.plot([np.median(b)], [i], '|', color='k', ms=11, mew=1.5, zorder=100)
ax.axvline(0, color='gray', ls='--', lw=0.8); ax.axvline(150, color='#b2182b', ls=':', lw=1.1)
ax.text(150, len(order) - 0.35, r'$\mathcal{B}>150$', color='#b2182b', fontsize=8, ha='left')
ax.set_yticks(range(len(order))); ax.set_yticklabels([AD[v] for v in order]); ax.set_xlim(LO, HI)
ax.set_xlabel(r'HF degradation  $\mathcal{B}$  (reference-relative sharpness loss; higher = more degraded)')
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(HERE / 'figs/hf_distribution.png', dpi=120, bbox_inches='tight'); print('wrote ablation fig')
