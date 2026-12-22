# LingBot v2 turn-matched copy (Dec-20) of ../readout_extra/readout_extra.py
#!/usr/bin/env python3
"""Reviewer-requested readout checks (2026-12-09), from existing rollouts and canonical flags. No new generation.
(1) No Critic direction pass under Farneback flow (rebuttal/analysis/flow/nocritic_20261209/flow_nocritic.csv) and, when
    present, Pi3X pose (rebuttal/analysis/pose/nocritic_20261209/*.csv). Same sign rule (`ok`, build_left.py) and the same
    near-static rule (ORB > 600, `static` in master.csv) as Table 7.
(2) Joint pass rate with Pi3X as the control readout: control fails if near-static or Pi3X sign test fails; quality flags
    (style, geometry, relocation, conjuration, HF) unchanged. Table-3 models: master.csv (branch A, left re-cal, one seat);
    ablations: ablation_soleseat.csv. Rollouts Pi3X cannot read (not near-static) are (a) counted as failures, (b) excluded.
    Pose sources as direction_by_readout_left.py (turn-matched / left re-cal clips for the matched models).
    CI: ours minus model, context bootstrap (30 contexts, 20,000 reps, default_rng(0)), variant (a).
(3) Quality failure rate (any of style, geometry, relocation, conjuration, HF) by realised motion: near-static rollouts,
    then moving rollouts in pooled quartiles of PCA motion magnitude sqrt(g0^2 + g1^2) (motion.csv), Table-3 models.
Writes CSVs next to this file."""
from pathlib import Path
import glob
import numpy as np, pandas as pd
AN = Path.home() / 'ARRWM/rebuttal/analysis'; NF = Path(__file__).resolve().parents[1]; HERE = Path(__file__).resolve().parent
src = (AN / 'turnmatch/build_left.py').read_text().split("show = [")[0].replace("__file__", repr(str(AN / 'turnmatch/build_left.py')))
g = {'__name__': 'bl'}; exec(src, g); ok, MT = g['ok'], g['MT']
T = lambda s: s.astype(str).eq('True')
po = pd.read_csv(AN / 'pose/pose_panelA_combined.csv'); po['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(po.window, po.dir)]
po = po[['model', 'scene', 'status_pi3x', 'obey_pi3x']]
def pose(fn, pre):
    p = pd.read_csv(fn); p['model'] = p.model.str.replace(pre, '', regex=False)
    p['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(p.window, p.dir)]
    return p.rename(columns={'status': 'status_pi3x', 'obey': 'obey_pi3x'})[['model', 'scene', 'status_pi3x', 'obey_pi3x']]
pm, pl = pose(MT / 'pose_matched.csv', 'tm_'), pose(MT / 'pose_left.csv', 'tml_')
nc = sorted(glob.glob(str(AN / 'pose/nocritic_20261209/pose_nocritic_pi3x.csv')))
if nc:
    x = pose(nc[0], ''); x['model'] = 'ours_nocritic'; po = pd.concat([po, x])
def pose_for(m):
    turn_dirs = ('L', 'R', 'FL', 'FR', 'BL', 'BR'); Ldirs = ('L', 'FL', 'BL')
    p = po[po.model == m].set_index('scene')
    if m in ('astra', 'matrixgame3', 'worldcam'):
        rt = pm[pm.model == m].set_index('scene'); p = pd.concat([p[~p.index.str.endswith(turn_dirs)], rt])
        if m in ('astra', 'matrixgame3', 'worldcam'):  # WorldCam left re-cal added 2026-12-09
            lt = pl[pl.model == m].set_index('scene'); p = pd.concat([p[~p.index.str.endswith(Ldirs)], lt])
    if m == 'lingbot2':  # Dec-19 per-side turn-matched clips (L 0.6, R 1.2 deg/frame)
        lt = pose(AN / 'turnmatch/lingbot_dec19/pose_full.csv', 'tml_'); lt = lt[lt.model == m].set_index('scene')
        lt = lt[~lt.index.str[:3].isin(['r11', 'r21'])]; p = pd.concat([p[~p.index.str.endswith(turn_dirs)], lt])
    return p[~p.index.duplicated(keep='last')]
M = pd.read_csv(HERE / 'master_lingbot_matched.csv'); A = pd.read_csv(NF / 'ablation_soleseat.csv')
Q = ['f_style', 'f_geom', 'f_reloc', 'f_conj', 'f_hf']
T3 = ['ours_pca8', 'minwm', 'matrixgame3', 'yume', 'worldcam', 'lingbot2', 'astra', 'abot', 'matrixgame']
ABL = ['ours_pca4', 'ours_pca2', 'ours_16node', 'ours_4node', 'ours_noatok', 'ours_noadaln', 'ours_nocritic']
def frame(m):
    base = M[M.model == m][['scene', 'dir', 'g0', 'g1', 'static']].copy()
    fl = A[A.model == m] if m in ABL else M[M.model == m]
    x = base.merge(fl[['scene'] + Q + ['legit']], on='scene', how='left')
    x[Q] = x[Q].apply(T); x['legit'] = T(x.legit); x['static'] = T(x.static)
    p = pose_for(m); x['status_pi3x'] = x.scene.map(p.status_pi3x); x['obey_pi3x'] = x.scene.map(p.obey_pi3x)
    return x

# (1) No Critic flow / pose direction pass
x = frame('ours_nocritic'); f = pd.read_csv(AN / 'flow/nocritic_20261209/flow_nocritic.csv')
f['scene'] = [f'r{int(w):02d}_{d}' for w, d in zip(f.window, f.dir)]; x = x.merge(f[['scene', 'div_mean', 'yaw_mean']], on='scene', how='left')
st = x.static.values
pca_fail = np.array([not ok(d, a, b) for d, a, b in zip(x.dir, x.g0, x.g1)])
flow_fail = np.array([not ok(d, a, b) for d, a, b in zip(x.dir, x.div_mean, x.yaw_mean)])
r1 = dict(model='ours_nocritic', n=len(x), near_static=int(st.sum()), missing_flow=int(x.div_mean.isna().sum()),
          pca=round(100 * (~(st | pca_fail)).mean(), 1), flow=round(100 * (~(st | flow_fail)).mean(), 1),
          flow_moving_only=round(100 * (~flow_fail[~st]).mean(), 1), pca_moving_only=round(100 * (~pca_fail[~st]).mean(), 1))
if nc:
    rp = st | (x.status_pi3x == 'ok').values
    r1.update(pose=round(100 * (~(st | (x.obey_pi3x != 1).values))[rp].mean(), 1), pose_n=int(rp.sum()))
pd.DataFrame([r1]).to_csv(HERE / 'nocritic_readouts.csv', index=False); print(pd.DataFrame([r1]).to_string(index=False))

# (2) Pi3X joint pass
rows, P = [], {}
for m in T3 + ABL:
    x = frame(m)
    if x.status_pi3x.isna().all(): rows.append(dict(model=m, note='no Pi3X rows')); continue
    st = x.static.values; read = (x.status_pi3x == 'ok').values; qfail = x[Q].any(axis=1).values
    cf = st | ~read | (x.obey_pi3x != 1).values                         # (a) unreadable = fail
    ja = ~cf & ~qfail; keep = st | read; jb = (~(st | (x.obey_pi3x != 1).values) & ~qfail)[keep]
    rows.append(dict(model=m, n=len(x), pca_joint=round(100 * x.legit.mean(), 1), pi3x_joint_unreadable_fail=round(100 * ja.mean(), 1),
                     pi3x_joint_unreadable_excluded=round(100 * jb.mean(), 1), n_scored_excluded=int(keep.sum()),
                     unreadable=int((~st & ~read).sum()), pi3x_ctrl_fail=round(100 * cf.mean(), 1)))
    P[m] = pd.Series(ja.astype(float), index=x.scene.str[:3].values).groupby(level=0).mean()
J = pd.DataFrame(rows); J.to_csv(HERE / 'pi3x_joint.csv', index=False); print(J.to_string(index=False))
rng = np.random.default_rng(0); ci = []
for m in T3[1:]:
    d = (P['ours_pca8'] - P[m]).values; idx = rng.integers(0, len(d), (20000, len(d))); bs = d[idx].mean(1)
    ci.append(dict(model=m, diff=round(100 * d.mean(), 1), lo=round(100 * np.percentile(bs, 2.5), 1), hi=round(100 * np.percentile(bs, 97.5), 1), contexts=len(d)))
C = pd.DataFrame(ci); C.to_csv(HERE / 'pi3x_joint_ci.csv', index=False); print(C.to_string(index=False))

# (3) quality by realised motion
mo = pd.read_csv(HERE / 'motion_lingbot_matched.csv'); print('motion.csv cols:', mo.columns.tolist()[:10])
mo['scene'] = mo.scene.astype(str); B = []
for m in T3 + ['ours_nocritic']:
    x = frame(m); x['mag'] = np.hypot(x.g0, x.g1); x['qfail'] = x[Q].any(axis=1); x['model'] = m; B.append(x)
B = pd.concat(B, ignore_index=True)
mv = B[~B.static & B.model.isin(T3)]; edges = np.quantile(mv.mag, [0, .25, .5, .75, 1.0]); edges[0], edges[-1] = -np.inf, np.inf
B['bin'] = np.where(B.static, 'near-static', pd.cut(B.mag, edges, labels=['Q1 (least)', 'Q2', 'Q3', 'Q4 (most)']).astype(str))
order = ['near-static', 'Q1 (least)', 'Q2', 'Q3', 'Q4 (most)']
R = B.groupby(['model', 'bin']).agg(n=('qfail', 'size'), quality_fail=('qfail', 'mean')).reset_index()
R['quality_fail'] = (100 * R.quality_fail).round(1); R.to_csv(HERE / 'quality_by_motion.csv', index=False)
W = R.pivot(index='model', columns='bin', values='quality_fail').reindex(T3 + ['ours_nocritic'])[order]
N = R.pivot(index='model', columns='bin', values='n').reindex(T3 + ['ours_nocritic'])[order].fillna(0).astype(int)
print('PCA magnitude quartile edges (moving rollouts, Table-3 models pooled):', np.round(np.quantile(mv.mag, [.25, .5, .75]), 3))
print('quality failure % by bin'); print(W.to_string()); print('n by bin'); print(N.to_string())
x = frame('ours_pca8'); st = x.static.values; pf = np.array([not ok(d, a, b) for d, a, b in zip(x.dir, x.g0, x.g1)])
print('Default PCA direction pass among moving rollouts:', round(100 * (~pf[~st]).mean(), 1), 'n moving', int((~st).sum()))
