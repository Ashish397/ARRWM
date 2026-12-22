#!/usr/bin/env python3
"""Decode camera poses into per-rollout direction verdicts (CPU). No per-video tuning; all constants fixed a priori.

Per window of 0.25 s (K=4 frames at 16 fps, K=2 at 8 fps), relative pose dP = P_c^-1 P_{c+1} (camera-to-world, OpenCV):
  z_c   = dP.t_z / median_depth(frame c)            scale-free forward progress (+ forward, - backward)
  psi_c = atan2(dP.R[0,2], dP.R[2,2]) in degrees    yaw (+ right, - left)
Clip: fwd = sum z_c, yaw = sum psi_c.  obey = sign(fwd) matches commanded throttle (if commanded) AND sign(yaw)
matches commanded yaw (if commanded) -- the same sign rule as SIFT `obey` in fleet_obey.csv.
status: ok | crash (estimator raised / wrong output) | nan (non-finite pose or depth) |
        jump (any window |psi_c| > 30 deg or |z_c| > 0.5, i.e. >120 deg/s or >2 median depths/s).
        [The relative rule |z_c| > 5*median|z_c| from the protocol draft was dropped after the smoke test: it flagged
        smooth accelerating trajectories (astra r03 FR, yume r03 BR) as jumps.]
WorldRoamBench-style reference labels per window: look fires if |psi_c| > 1.0 deg; move fires if |z_c| > 0.005 and the
translation lies within 60 deg of +-z.  win_axis = fraction of windows whose decoded commanded axes match the command;
win_strict = fraction whose full label (incl. 'none' on uncommanded axes) equals the command.

Usage: pose_decode.py RAW_DIR OUT.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WIN_S = 0.25
CMD = {'F': (1, 0), 'FR': (1, 1), 'R': (0, 1), 'BR': (-1, 1), 'B': (-1, 0), 'BL': (-1, -1), 'L': (0, -1), 'FL': (1, -1)}


def decode(z):
    st = str(z['status'])
    row = dict(model=str(z['model']), window=int(z['window']), dir=str(z['dir']), status=st,
               n_frames=int(z['n_frames']) if 'n_frames' in z else 0, runtime=float(z['runtime']),
               err=str(z['err']) if 'err' in z else '')
    if st != 'ok':
        return row
    P = z['c2w'].astype(np.float64)
    dmed = z['dmed'].astype(np.float64)
    K = int(round(WIN_S * float(z['f_t'])))
    idx = np.arange(0, P.shape[0], K)
    if len(idx) < 2 or not (np.isfinite(P).all() and np.isfinite(dmed[idx[:-1]]).all() and (dmed[idx[:-1]] > 0).all()):
        row['status'] = 'nan'
        return row
    zs, ps, xs, ok_cone = [], [], [], []
    for a, b in zip(idx[:-1], idx[1:]):
        dP = np.linalg.inv(P[a]) @ P[b]
        t, Rm = dP[:3, 3], dP[:3, :3]
        zs.append(t[2] / dmed[a])
        xs.append(t[0] / dmed[a])
        ps.append(np.degrees(np.arctan2(Rm[0, 2], Rm[2, 2])))
        n = np.linalg.norm(t)
        ok_cone.append(n > 0 and abs(t[2]) / n > np.cos(np.radians(60)))
    zs, ps, xs, ok_cone = map(np.array, (zs, ps, xs, ok_cone))
    fwd, yaw = zs.sum(), ps.sum()
    if np.abs(ps).max() > 30 or np.abs(zs).max() > 0.5:
        row['status'] = 'jump'
    th, yw = CMD[row['dir']]
    ob = True
    if th:
        ob &= bool(np.sign(fwd) == th)
    if yw:
        ob &= bool(np.sign(yaw) == yw)
    lab_t = np.where(ok_cone & (np.abs(zs) > 0.005), np.sign(zs), 0)
    lab_y = np.where(np.abs(ps) > 1.0, np.sign(ps), 0)
    ax = np.ones(len(zs), bool)
    if th:
        ax &= lab_t == th
    if yw:
        ax &= lab_y == yw
    strict = (lab_t == th) & (lab_y == yw)
    row.update(fwd=fwd, yaw=yaw, lat=xs.sum(), n_win=len(zs), max_abs_psi=np.abs(ps).max(), max_abs_z=np.abs(zs).max(),
               obey_raw=int(ob), win_axis=ax.mean(), win_strict=strict.mean())
    if 'focal' in z and np.ndim(z['focal']) == 0:
        row['focal_px'] = float(z['focal'])
    return row


def main():
    raw, out = Path(sys.argv[1]), sys.argv[2]
    rows = [decode(np.load(f, allow_pickle=False)) for f in sorted(raw.glob('*.npz'))]
    df = pd.DataFrame(rows)
    df['obey'] = np.where(df.status == 'ok', df.get('obey_raw', np.nan), np.nan)
    df.sort_values(['model', 'window', 'dir']).to_csv(out, index=False)
    print(df.groupby('model').status.value_counts().unstack(fill_value=0))


if __name__ == '__main__':
    main()
