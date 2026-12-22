#!/usr/bin/env python3
"""Left vs right turning in real FrodoBots footage, at matched |PCA yaw| and |PCA throttle|.

Data: all raw rides with sensors (rebuttal/analysis/data/sensors, 0.6 s windows on the corrected motion-chunk grid with
the 0.5 s camera/IMU offset, exactly as headline_regrid.collect('corrected-0.5s'); same windows as pca_to_rover_map.py).
  pc0, pc1 : squashed PCA throttle / yaw, relative to the no-motion point (the model's action coordinates).
  fwd      : mean wheel speed of the 4 wheels (rpm), signed (+ forward).
  ang      : recorded steering command.   gyro: gyroscope axis 0 (deg/s), one sample per ~1.14 s, NaN when absent.

Sign conventions (checked, printed below):
  * PCA yaw: + = right. The benchmark's R command is g1 = +1 and blinded people judged its rollouts as turning right.
  * gyro and recorded command: their signs are fixed from their correlation with PCA yaw (expected negative: + = left,
    the usual counter-clockwise-positive convention). Rotation is then expressed as 'toward the side PCA yaw names'.
Gyro bias: median gyro over stationary windows (|fwd| < 5 rpm) with no steering command (ang == 0) and |pc1| < 0.1.
States: stationary |fwd| < 5 rpm; forward fwd > 20 rpm; reverse fwd < -20 rpm (5-20 rpm left out as ambiguous).
CIs: 95% percentile intervals from a ride-level cluster bootstrap (2,000 resamples, rng 0).
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

AN = Path.home() / 'ARRWM/rebuttal/analysis'; sys.path.insert(0, str(AN))
import headline_regrid as hr  # noqa: E402

HERE = Path(__file__).resolve().parent
D = hr.collect('corrected-0.5s')
d = pd.DataFrame({k: D[k] for k in ('pc0', 'pc1', 'ang', 'fwd', 'gyro', 'ride')})
print(f'windows {len(d):,}  rides {d.ride.nunique():,}  with gyro {d.gyro.notna().sum():,}')

g = d.dropna(subset=['gyro'])
c_gyro = np.corrcoef(g.pc1, g.gyro)[0, 1]; c_ang = np.corrcoef(d.pc1, d.ang)[0, 1]
s_g, s_a = -np.sign(c_gyro), -np.sign(c_ang)          # multiply so that + = left, like a CCW-positive gyro
print(f'corr(pc1, gyro) = {c_gyro:+.3f}  corr(pc1, command) = {c_ang:+.3f}  -> gyro sign {s_g:+.0f}, command sign {s_a:+.0f}')
d['gyro_l'] = s_g * d.gyro                             # + = rotating left (deg/s)
d['cmd_l'] = s_a * d.ang                               # + = commanded left
bias_mask = (d.fwd.abs() < 5) & (d.ang == 0) & (d.pc1.abs() < 0.1) & d.gyro.notna()
bias = float(d.gyro_l[bias_mask].median())
print(f'gyro bias (left-positive units) = {bias:+.2f} deg/s over {bias_mask.sum():,} windows '
      f'(|gyro - bias| median {np.median(np.abs(d.gyro_l[bias_mask] - bias)):.2f})')
d['rot_l'] = d.gyro_l - bias                           # bias-corrected, + = left
d['side'] = np.where(d.pc1 < 0, 'left', 'right')
d['toward'] = np.where(d.side == 'left', d.rot_l, -d.rot_l)   # rotation toward the side PCA yaw names
d['abs_rot'] = d.rot_l.abs()
d['state'] = np.select([d.fwd.abs() < 5, d.fwd > 20, d.fwd < -20], ['stationary', 'forward', 'reverse'], 'ambiguous')
YB = [0.1, 0.2, 0.35, 0.5, 0.7, 1.0001]; TB = [0, 0.3, 0.6, 1.0001]
d['ybin'] = pd.cut(d.pc1.abs(), YB, right=False); d['tbin'] = pd.cut(d.pc0.abs(), TB, right=False)

rng = np.random.default_rng(0); NB = 2000
def ride_groups(x):
    return [v.values for _, v in x.groupby('ride', observed=True)]
def boot_median(groups):
    if not groups: return (np.nan, np.nan)
    idx = rng.integers(0, len(groups), (NB, len(groups)))
    meds = [np.median(np.concatenate([groups[i] for i in row])) for row in idx]
    return tuple(np.round(np.percentile(meds, [2.5, 97.5]), 2))
def boot_diff(gl, gr):
    if not gl or not gr: return (np.nan, np.nan)
    il = rng.integers(0, len(gl), (NB, len(gl))); ir = rng.integers(0, len(gr), (NB, len(gr)))
    diffs = [np.median(np.concatenate([gl[i] for i in a])) - np.median(np.concatenate([gr[i] for i in b])) for a, b in zip(il, ir)]
    return tuple(np.round(np.percentile(diffs, [2.5, 97.5]), 2))

rows = []
w = d[d.gyro.notna() & (d.state != 'ambiguous') & d.ybin.notna()]
for (st, yb), cell in w.groupby(['state', 'ybin'], observed=True):
    r = dict(state=st, abs_pca_yaw=str(yb))
    sides = {}
    for sd in ('left', 'right'):
        x = cell[cell.side == sd]
        sides[sd] = x
        r[f'{sd}_windows'] = len(x); r[f'{sd}_rides'] = x.ride.nunique()
        r[f'{sd}_median_abs_rot'] = round(float(x.abs_rot.median()), 2) if len(x) else np.nan
        r[f'{sd}_abs_ci'] = boot_median([v.values for _, v in x.groupby('ride').abs_rot]) if len(x) >= 20 else (np.nan, np.nan)
        r[f'{sd}_median_toward'] = round(float(x.toward.median()), 2) if len(x) else np.nan
        r[f'{sd}_pct_right_direction'] = round(100 * float((x.toward > 0).mean()), 1) if len(x) else np.nan
    if min(len(sides['left']), len(sides['right'])) >= 20:
        r['left_minus_right_abs'] = round(r['left_median_abs_rot'] - r['right_median_abs_rot'], 2)
        r['diff_ci'] = boot_diff([v.values for _, v in sides['left'].groupby('ride').abs_rot],
                                 [v.values for _, v in sides['right'].groupby('ride').abs_rot])
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(HERE / 'left_right_by_state.csv', index=False)

# forward travel, also matched on |PCA throttle|
rows = []
f = w[w.state == 'forward']
for (yb, tb), cell in f.groupby(['ybin', 'tbin'], observed=True):
    r = dict(abs_pca_yaw=str(yb), abs_pca_throttle=str(tb))
    for sd in ('left', 'right'):
        x = cell[cell.side == sd]; r[f'{sd}_windows'] = len(x); r[f'{sd}_rides'] = x.ride.nunique()
        r[f'{sd}_median_abs_rot'] = round(float(x.abs_rot.median()), 2) if len(x) else np.nan
    if min(r['left_windows'], r['right_windows']) >= 20:
        r['left_minus_right_abs'] = round(r['left_median_abs_rot'] - r['right_median_abs_rot'], 2)
        r['diff_ci'] = boot_diff([v.values for _, v in cell[cell.side == 'left'].groupby('ride').abs_rot],
                                 [v.values for _, v in cell[cell.side == 'right'].groupby('ride').abs_rot])
    rows.append(r)
TT = pd.DataFrame(rows); TT.to_csv(HERE / 'left_right_forward_by_throttle.csv', index=False)

# recorded steering commands and PCA yaw while travelling (all windows, gyro not needed)
rows = []
for st in ('forward', 'reverse', 'stationary'):
    x = d[d.state == st]; n = len(x)
    for sd, m in (('left', x.cmd_l > 0), ('right', x.cmd_l < 0)):
        a = x.cmd_l[m].abs()
        rows.append(dict(state=st, side=sd, windows_in_state=n, pct_windows_commanded=round(100 * m.mean(), 2),
                         median_abs_cmd=round(float(a.median()), 3) if len(a) else np.nan,
                         pct_0_0p2=round(100 * float((a <= 0.2).mean()), 1), pct_0p2_0p5=round(100 * float(((a > 0.2) & (a <= 0.5)).mean()), 1),
                         pct_0p5_0p85=round(100 * float(((a > 0.5) & (a <= 0.85)).mean()), 1), pct_above_0p85=round(100 * float((a > 0.85).mean()), 1),
                         pct_pca_yaw_side=round(100 * float(((x.pc1 < -0.1) if sd == 'left' else (x.pc1 > 0.1)).mean()), 2),
                         pct_pca_yaw_side_0p35_0p5=round(100 * float((((-x.pc1) if sd == 'left' else x.pc1).between(0.35, 0.5, inclusive='left')).mean()), 2)))
C = pd.DataFrame(rows); C.to_csv(HERE / 'commands_left_right.csv', index=False)

json.dump(dict(windows=len(d), rides=int(d.ride.nunique()), gyro_windows=int(d.gyro.notna().sum()),
               corr_pc1_gyro=c_gyro, corr_pc1_cmd=c_ang, gyro_bias_degps=bias, bias_windows=int(bias_mask.sum())),
          open(HERE / 'meta.json', 'w'), indent=1)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(T.to_string(index=False)); print(); print(TT.to_string(index=False)); print(); print(C.to_string(index=False))

# PCA yaw reading of physically straight motion (no command, |bias-corrected gyro| < 1 deg/s), by state
rows = []
for st in ('stationary', 'forward', 'reverse'):
    x = d[(d.state == st) & (d.ang == 0) & d.gyro.notna() & (d.rot_l.abs() < 1)]
    gr = [v.values for _, v in x.groupby('ride').pc1]
    rows.append(dict(state=st, windows=len(x), rides=x.ride.nunique(), median_pca_yaw=round(float(x.pc1.median()), 3),
                     ci=boot_median(gr) if len(x) >= 20 else (np.nan, np.nan), pct_right=round(100 * float((x.pc1 > 0).mean()), 1)))
Z = pd.DataFrame(rows); Z.to_csv(HERE / 'straight_pca_yaw.csv', index=False); print(); print(Z.to_string(index=False))
