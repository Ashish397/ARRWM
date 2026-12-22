#!/usr/bin/env python3
"""Summaries + agreement for the camera-pose readout (CPU).
Usage: pose_analyse.py OUTDIR est1[,est2,...]   (reads OUTDIR/pose_panelA_<est>.csv; first two form the ABSTAIN pair)
Writes OUTDIR/summary_<est>.csv, OUTDIR/summary_combined.csv, OUTDIR/agreement.csv, OUTDIR/pose_panelA_combined.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EV = Path.home() / 'ARRWM/grids/eval/out'
CMD = {'F': (1, 0), 'FR': (1, 1), 'R': (0, 1), 'BR': (-1, 1), 'B': (-1, 0), 'BL': (-1, -1), 'L': (0, -1), 'FL': (1, -1)}
NAME = {'ours_pca8': 'Default (pca8)', 'ours_16node': 'Batch64 (16node)', 'ours_4node': 'Batch16 (4node)',
        'ours_noadaln': 'No AdaLN', 'ours_noatok': 'No Act. Tok.', 'ours_pca2': 'pca2', 'ours_pca4': 'pca4',
        'minwm': 'minWM', 'worldcam': 'WorldCam', 'astra': 'Astra', 'matrixgame': 'Matrix-Game',
        'worldplay': 'WorldPlay', 'yume': 'Yume', 'matrixgame3': 'Matrix-Game 3.0', 'lingbot1': 'LingBot-World v1', 'lingbot2': 'LingBot-World v2'}


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return np.nan
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def per_model(df):
    out = []
    for m, g in df.groupby('model', sort=False):
        ok = g[g.status == 'ok']
        back = ok[ok.dir.isin(['B', 'BL', 'BR'])]
        yawc = ok[ok.dir.map(lambda d: CMD[d][1] != 0)]
        out.append(dict(model=m, name=NAME.get(m, m), n=len(g),
                        fail_pct=100 * np.mean(g.status != 'ok'),
                        crash=int((g.status == 'crash').sum()), nan=int((g.status == 'nan').sum()),
                        jump=int((g.status == 'jump').sum()),
                        obey_decided_pct=100 * ok.obey.mean() if len(ok) else np.nan,
                        obey_lower_pct=100 * ok.obey.sum() / len(g),
                        back_correct_pct=100 * np.mean(back.fwd < 0) if len(back) else np.nan, n_back=len(back),
                        yaw_correct_pct=100 * np.mean(np.sign(yawc.yaw) == yawc.dir.map(lambda d: CMD[d][1])) if len(yawc) else np.nan,
                        win_axis_pct=100 * ok.win_axis.mean() if len(ok) else np.nan,
                        win_strict_pct=100 * ok.win_strict.mean() if len(ok) else np.nan))
    return pd.DataFrame(out)


def combine(a, b, na, nb):
    k = ['model', 'window', 'dir']
    m = a[k + ['status', 'fwd', 'yaw', 'obey']].merge(b[k + ['status', 'fwd', 'yaw', 'obey']], on=k, suffixes=('_' + na, '_' + nb))
    rows = []
    for _, r in m.iterrows():
        th, yw = CMD[r.dir]
        sa, sb = r['status_' + na], r['status_' + nb]
        if sa != 'ok' or sb != 'ok':
            st, ob = 'FAIL', np.nan
        else:
            agree = True
            if th:
                agree &= np.sign(r['fwd_' + na]) == np.sign(r['fwd_' + nb])
            if yw:
                agree &= np.sign(r['yaw_' + na]) == np.sign(r['yaw_' + nb])
            st, ob = ('DECIDED', r['obey_' + na]) if agree else ('ABSTAIN', np.nan)
        rows.append(dict(model=r.model, window=r.window, dir=r.dir, status=st, obey=ob))
    return m.merge(pd.DataFrame(rows), on=k)


def main():
    od = Path(sys.argv[1])
    ests = sys.argv[2].split(',')
    D = {e: pd.read_csv(od / f'pose_panelA_{e}.csv') for e in ests}
    for e, df in D.items():
        per_model(df).to_csv(od / f'summary_{e}.csv', index=False, float_format='%.1f')
    # references
    sift = pd.read_csv(EV / 'fleet_obey.csv')
    pca = pd.read_csv(EV / 'fleet_obey_pca.csv')
    leg = pd.read_csv(EV / 'legit_v2_scored.csv')
    for t in (pca, leg):
        t['window'] = t.scene.str[1:3].astype(int)
        t['dir'] = t.scene.str.split('_').str[1]
    leg['model'] = leg.model.map(lambda s: s if s in NAME and not s.startswith('ours') else ('ours_' + s if 'ours_' + s in NAME else s))
    k = ['model', 'window', 'dir']
    ref = sift[k + ['obey', 'recession', 'tx', 'g0', 'g1']].rename(columns={'obey': 'sift_obey'}) \
        .merge(pca[k + ['obey']].rename(columns={'obey': 'pca_obey'}), on=k, how='left') \
        .merge(leg[k + ['f_dis']], on=k, how='left')
    agr = []
    for e, df in D.items():
        x = df[df.status == 'ok'].merge(ref, on=k, how='inner')
        for m, g in list(x.groupby('model', sort=False)) + [('ALL', x)]:
            row = dict(estimator=e, model=m, name=NAME.get(m, m), n=len(g))
            for col in ('sift_obey', 'pca_obey'):
                h = g.dropna(subset=[col])
                row[f'agree_{col}_pct'] = 100 * np.mean(h.obey == h[col]) if len(h) else np.nan
                row[f'kappa_{col}'] = kappa(h.obey, h[col])
            h = g.dropna(subset=['f_dis'])
            pd_ok = (~h.f_dis.astype(bool)).astype(int)  # PCA direction pass (f_dis=False)
            row['agree_pca_fdis_pct'] = 100 * np.mean(h.obey == pd_ok) if len(h) else np.nan
            row['kappa_pca_fdis'] = kappa(h.obey, pd_ok)
            th = g[g.dir.map(lambda d: CMD[d][0] != 0)]
            yw = g[g.dir.map(lambda d: CMD[d][1] != 0)]
            row['throttle_sign_agree_sift_pct'] = 100 * np.mean(np.sign(th.fwd) == np.sign(-th.recession))
            row['throttle_sign_agree_pca_pct'] = 100 * np.mean(np.sign(th.fwd) == np.sign(th.g0))
            row['yaw_sign_agree_sift_pct'] = 100 * np.mean(np.sign(yw.yaw) == np.sign(-yw.tx))
            row['yaw_sign_agree_pca_pct'] = 100 * np.mean(np.sign(yw.yaw) == np.sign(yw.g1))
            agr.append(row)
    pd.DataFrame(agr).to_csv(od / 'agreement.csv', index=False, float_format='%.3f')
    if len(ests) >= 2:
        c = combine(D[ests[0]], D[ests[1]], ests[0], ests[1])
        c.to_csv(od / 'pose_panelA_combined.csv', index=False)
        rows = []
        for m, g in c.groupby('model', sort=False):
            dcd = g[g.status == 'DECIDED']
            rows.append(dict(model=m, name=NAME.get(m, m), n=len(g), decided_pct=100 * len(dcd) / len(g),
                             abstain_pct=100 * np.mean(g.status == 'ABSTAIN'), fail_pct=100 * np.mean(g.status == 'FAIL'),
                             obey_decided_pct=100 * dcd.obey.mean() if len(dcd) else np.nan,
                             obey_lower_pct=100 * dcd.obey.sum() / len(g),
                             back_correct_decided_pct=100 * np.mean(dcd[dcd.dir.isin(['B', 'BL', 'BR'])][f'fwd_{ests[0]}'] < 0)
                             if len(dcd[dcd.dir.isin(['B', 'BL', 'BR'])]) else np.nan))
        pd.DataFrame(rows).to_csv(od / 'summary_combined.csv', index=False, float_format='%.1f')
        # inter-estimator sign agreement on commanded axes (both ok)
        both = c[(c[f'status_{ests[0]}'] == 'ok') & (c[f'status_{ests[1]}'] == 'ok')]
        th = both[both.dir.map(lambda d: CMD[d][0] != 0)]
        yw = both[both.dir.map(lambda d: CMD[d][1] != 0)]
        print(f'{ests[0]} vs {ests[1]}: throttle sign agree {100 * np.mean(np.sign(th[f"fwd_{ests[0]}"]) == np.sign(th[f"fwd_{ests[1]}"])):.1f}% '
              f'(n={len(th)}), yaw sign agree {100 * np.mean(np.sign(yw[f"yaw_{ests[0]}"]) == np.sign(yw[f"yaw_{ests[1]}"])):.1f}% (n={len(yw)})')
    for e in ests:
        print(e)
        print(pd.read_csv(od / f'summary_{e}.csv').to_string(index=False))
    if len(ests) >= 2:
        print(pd.read_csv(od / 'summary_combined.csv').to_string(index=False))
    print(pd.read_csv(od / 'agreement.csv')[['estimator', 'model', 'n', 'agree_sift_obey_pct', 'kappa_sift_obey',
                                             'agree_pca_obey_pct', 'kappa_pca_obey', 'agree_pca_fdis_pct']].to_string(index=False))


if __name__ == '__main__':
    main()
