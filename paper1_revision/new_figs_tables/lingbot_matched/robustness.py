# LingBot v2 turn-matched copy (Dec-20) of ../robustness/robustness.py
#!/usr/bin/env python3
"""Reviewer-C robustness checks (2026-12-09), existing flags and blur scores only.
(1) HF leave-self-out: the deployed HF reference is the per-scene median d_blur over the six original externals
    (astra, matrixgame, minwm, worldcam, worldplay, yume) plus one seat for our family (the scored variant itself for ours,
    ours_pca8 for externals); f_hf = median - d_blur > 150 (grids/eval/build_final_flags.py B_of). Here the scored model's
    own column is dropped from the median (median of the remaining six). Models outside the panel (Matrix-Game 3.0, LingBot,
    ABot) are unaffected. Turn-matched Astra / WorldCam turn clips take d_blur from their regenerated-clip scoring
    (turnmatch/matched/score and score_left); the canonical rule is first reproduced exactly against master.csv /
    ablation_soleseat.csv.
(2) Drop-one-check: joint pass rate with each quality check ignored in turn (control always kept).
Rates over the 240 rollouts per model. Context bootstrap as bootstrap_ci.py for Default minus model."""
from pathlib import Path
import glob
import numpy as np, pandas as pd
H = Path.home() / 'ARRWM'; NF = Path(__file__).resolve().parents[1]; HERE = Path(__file__).resolve().parent
MT = H / 'rebuttal/analysis/turnmatch/matched'
EXT = ['astra', 'matrixgame', 'minwm', 'worldcam', 'worldplay', 'yume']; REP = 'ours_pca8'
D = pd.read_csv(H / 'grids/eval/out/fleet_hf.csv').pivot(index='scene', columns='model', values='d_blur')
T = lambda s: s.astype(str).eq('True')
M = pd.read_csv(HERE / 'master_lingbot_matched.csv'); A = pd.read_csv(NF / 'ablation_soleseat.csv')
T3 = ['ours_pca8', 'minwm', 'matrixgame3', 'yume', 'worldcam', 'lingbot2', 'astra', 'abot', 'matrixgame']
ABL = ['ours_pca4', 'ours_pca2', 'ours_16node', 'ours_4node', 'ours_noatok', 'ours_noadaln']
Q = ['f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf']
def turn_dblur(m):
    out = {}
    for sub, dirs in (('score', ('R', 'FR', 'BR')), ('score_left', ('L', 'FL', 'BL'))):
        fs = [f for f in glob.glob(str(MT / sub / m / '**/cpu_chunk_*.csv'), recursive=True) if Path(f).stat().st_size > 0]
        c = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates('scene')
        c = c[c.scene.str.split('_').str[1].isin(dirs)]; out.update(dict(zip(c.scene, c.d_blur)))
    return out
rows, legit_new = [], {}
for m in T3 + ABL:
    fl = (A if m in ABL else M); x = fl[fl.model == m].copy()
    for c in Q + ['legit']: x[c] = T(x[c])
    x['f_ctrl'] = T(M[M.model == m].set_index('scene').loc[x.scene, 'f_ctrl']).values
    if m not in EXT and not m.startswith('ours_'):
        x['f_hf_loo'] = x.f_hf; member = False
    else:
        member = True; d = x.scene.map(D[m]) if m in D else None
        if m in ('astra', 'worldcam'):
            td = turn_dblur(m); turn = ~x.scene.str.endswith(('_F', '_B')); d = d.where(~turn, x.scene.map(td))
        others = [e for e in EXT if e != m]
        seat = (lambda s, dd: dd) if m.startswith('ours_') else (lambda s, dd: D.loc[s, REP])
        canon = np.array([np.median(list(D.loc[s, EXT].values) + [seat(s, dd)]) - dd for s, dd in zip(x.scene, d)])
        loo = np.array([np.median(list(D.loc[s, others].values) + ([] if m.startswith('ours_') else [D.loc[s, REP]])) - dd for s, dd in zip(x.scene, d)])
        rep = int(((canon > 150) != x.f_hf.values).sum()); assert rep == 0, (m, rep, 'canonical HF not reproduced')
        x['f_hf_loo'] = loo > 150
    j = ~x.f_ctrl & ~x[['f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf_loo']].any(axis=1)
    r = dict(model=m, panel_member=member, hf=round(100 * x.f_hf.mean(), 1), hf_loo=round(100 * x.f_hf_loo.mean(), 1),
             joint=round(100 * x.legit.mean(), 1), joint_hf_loo=round(100 * j.mean(), 1))
    for q in Q:
        keep = [c for c in Q if c != q]; r[f'joint_drop_{q[2:]}'] = round(100 * (~x.f_ctrl & ~x[keep].any(axis=1)).mean(), 1)
    rows.append(r); legit_new[m] = pd.Series(j.astype(float).values, index=x.scene.str[:3].values).groupby(level=0).mean()
R = pd.DataFrame(rows); R.to_csv(HERE / 'robustness.csv', index=False); pd.set_option('display.width', 250); print(R.to_string(index=False))
rng = np.random.default_rng(0); ci = []
for m in T3[1:]:
    dd = (legit_new['ours_pca8'] - legit_new[m]).values; idx = rng.integers(0, len(dd), (20000, len(dd))); bs = dd[idx].mean(1)
    ci.append(dict(model=m, diff=round(100 * dd.mean(), 1), lo=round(100 * np.percentile(bs, 2.5), 1), hi=round(100 * np.percentile(bs, 97.5), 1)))
C = pd.DataFrame(ci); C.to_csv(HERE / 'hf_loo_ci.csv', index=False); print('Default minus model, HF leave-self-out:'); print(C.to_string(index=False))
# Default minus minWM / Matrix-Game 3.0 with each check dropped (same bootstrap, fresh rng per check)
P = {}
for m in T3:
    fl = (A if m in ABL else M); x = fl[fl.model == m].copy()
    for c in Q: x[c] = T(x[c])
    x['f_ctrl'] = T(M[M.model == m].set_index('scene').loc[x.scene, 'f_ctrl']).values; P[m] = x
dc = []
for q in Q:
    keep = [c for c in Q if c != q]
    s = {m: pd.Series((~P[m].f_ctrl & ~P[m][keep].any(axis=1)).astype(float).values, index=P[m].scene.str[:3].values).groupby(level=0).mean() for m in T3}
    rng = np.random.default_rng(0)
    for m in T3[1:]:
        dd = (s['ours_pca8'] - s[m]).values; idx = rng.integers(0, len(dd), (20000, len(dd))); bs = dd[idx].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        dc.append(dict(dropped=q[2:], model=m, diff=round(100 * dd.mean(), 1), lo=round(100 * lo, 1), hi=round(100 * hi, 1), sig=bool(lo > 0 or hi < 0)))
DC = pd.DataFrame(dc); DC.to_csv(HERE / 'drop_one_ci.csv', index=False)
print(DC[DC.model.isin(['minwm', 'matrixgame3'])].to_string(index=False))
print('significant leads over the other six baselines, per dropped check:', DC[~DC.model.isin(['minwm', 'matrixgame3'])].groupby('dropped').sig.sum().to_dict())
