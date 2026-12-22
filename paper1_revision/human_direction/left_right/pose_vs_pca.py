#!/usr/bin/env python3
"""Physical turning (Pi3X camera pose) against realised PCA yaw, left vs right, in real and generated footage.

Same estimator and settings on both sides (Pi3X, frames resampled to 8 fps, heading change psi = atan2(R02, R22) in
degrees, OpenCV axes, + = right). Units: degrees of heading change per 12-frame chunk (0.6 s of source video; the
generator's frames are source-rate frames, so 12 generated frames = one chunk).
  Real: the 56 human-labelled FrodoBots clips; per-chunk pose exactly as rebuttal/analysis/posehuman/score_pose.py
        (stillcal + posehuman pose_raw), joined to the per-chunk CoTracker-PCA readout (flow/clip_vs_command_chunks_62.csv).
  Generated: Default (ours_pca8), the 240 feature-valid benchmark rollouts; pose = Pi3X total heading over the
        96 generated frames (pose/pose_panelA_pi3x.csv) / 8 chunks; realised PCA = the per-rollout g0, g1 used by the
        control verdict (new_figs_tables/master.csv; mean over the 8 generated chunks).
Commanded PCA: pure turns |g1| = 0.5, diagonals |g0| = |g1| = 0.354.
Expected physical turn for a generated rollout: median real heading change per chunk over real chunks on the same side
with |PCA yaw| within +/-0.075 of the rollout's realised |g1| and PCA throttle within +/-0.15 of its realised g0
(at least 15 chunks). CIs: 95% bootstrap over rollouts (generated, 2,000 resamples) or clips (real).
"""
import glob, re
from pathlib import Path
import numpy as np, pandas as pd

H = Path.home() / 'ARRWM'; AN = H / 'rebuttal/analysis'; HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(0); NB = 2000

# ---------------- real: per-chunk pose (as score_pose.py) + per-chunk PCA ----------------
raw = {}
for f in glob.glob(str(AN / 'stillcal/pose_raw/*.npz')) + glob.glob(str(AN / 'posehuman/pose_raw/*.npz')):
    m = re.search(r'real_(clip_\d+)_j(\d+)_r\d+_F\.npz', f); raw[(m[1], int(m[2]))] = f
rows = []
for (clip, j0), f in sorted(raw.items()):
    z = np.load(f, allow_pickle=False)
    if str(z['status']) != 'ok': continue
    P, dm, ft = z['c2w'].astype(float), z['dmed'].astype(float), float(z['f_t']); n = P.shape[0]
    for k in (range(j0, j0 + 5) if j0 < 90 else range(90, 100)):
        a, b = int(round(0.6 * (k - j0) * ft)), min(n - 1, int(round(0.6 * (k - j0 + 1) * ft)))
        if b <= a or not (dm[a] > 0): continue
        R = (np.linalg.inv(P[a]) @ P[b])[:3, :3]
        rows.append(dict(clip=clip, j=k, pose_yaw=np.degrees(np.arctan2(R[0, 2], R[2, 2]))))
PM = pd.DataFrame(rows)
C = pd.read_csv(AN / 'flow/clip_vs_command_chunks_62.csv')[['clip', 'j', 'pca_fwd', 'pca_yaw']]
RL = PM.merge(C, on=['clip', 'j'])
print(f'real: {len(RL):,} chunks with pose and PCA, {RL['clip'].nunique()} clips; corr(pca_yaw, pose_yaw) = '
      f'{np.corrcoef(RL.pca_yaw, RL.pose_yaw)[0, 1]:+.3f} (positive = both right-positive)')
RL['side'] = np.where(RL.pca_yaw < 0, 'left', 'right')
RL['toward'] = np.where(RL.side == 'left', -RL.pose_yaw, RL.pose_yaw)     # heading change toward the PCA side (deg/chunk)
RL['state'] = np.select([RL.pca_fwd > 0.1, RL.pca_fwd < -0.1], ['forward', 'reverse'], 'on the spot')

def boot_med(x, groups=None):
    x = np.asarray(x)
    if len(x) < 5: return (np.nan, np.nan)
    if groups is None:
        m = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(NB)]
    else:
        g = pd.Series(x).groupby(np.asarray(groups)).apply(np.asarray).tolist()
        m = [np.median(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(NB)]
    return tuple(np.round(np.percentile(m, [2.5, 97.5]), 2))

# real reference table: heading toward the side per chunk, by state, side, |PCA yaw| bin
bins = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0001]
RL['ybin'] = pd.cut(RL.pca_yaw.abs(), bins, right=False)
ref = []
for (st, sd, yb), x in RL.dropna(subset=['ybin']).groupby(['state', 'side', 'ybin'], observed=True):
    ref.append(dict(state=st, side=sd, abs_pca_yaw=str(yb), chunks=len(x), clips=x['clip'].nunique(),
                    median_abs_pca_yaw=round(float(x.pca_yaw.abs().median()), 3),
                    median_deg_per_chunk_toward=round(float(x.toward.median()), 2), ci=boot_med(x.toward.values, x['clip'].values),
                    deg_per_unit_pca=round(float((x.toward / x.pca_yaw.abs()).median()), 2)))
REF = pd.DataFrame(ref); REF.to_csv(HERE / 'real_pose_vs_pca.csv', index=False)

# ---------------- generated: Default rollouts ----------------
M = pd.read_csv(H / 'paper1_revision/new_figs_tables/master.csv'); M = M[M.model == 'ours_pca8'][['scene', 'dir', 'g0', 'g1']]
Pz = pd.read_csv(AN / 'pose/pose_panelA_pi3x.csv'); Pz = Pz[(Pz.model == 'ours_pca8') & (Pz.status == 'ok')]
Pz['scene'] = [f'r{w:02d}_{d}' for w, d in zip(Pz.window, Pz.dir)]
G = M.merge(Pz[['scene', 'yaw']], on='scene')
G['deg_per_chunk'] = G.yaw / 8.0
CMD = {'L': ('left', 0.0, 0.5), 'R': ('right', 0.0, 0.5), 'FL': ('left', 0.354, 0.354), 'FR': ('right', 0.354, 0.354),
       'BL': ('left', -0.354, 0.354), 'BR': ('right', -0.354, 0.354)}
G = G[G.dir.isin(CMD)].copy()
G['side'] = G.dir.map(lambda d: CMD[d][0]); G['cmd_abs_yaw'] = G.dir.map(lambda d: CMD[d][2])
G['real_abs_g1_toward'] = np.where(G.side == 'left', -G.g1, G.g1)          # realised PCA yaw toward the commanded side
G['toward'] = np.where(G.side == 'left', -G.deg_per_chunk, G.deg_per_chunk)

def expected(r):
    x = RL[(RL.side == r.side) & ((RL.pca_yaw.abs() - abs(r.g1)).abs() <= 0.075) & ((RL.pca_fwd - r.g0).abs() <= 0.15)]
    return (float(x.toward.median()) if len(x) >= 15 else np.nan), len(x)
ex = [expected(r) for r in G.itertuples()]
G['expected_real_deg'] = [e[0] for e in ex]; G['n_real_match'] = [e[1] for e in ex]
G['shortfall'] = G.toward - G.expected_real_deg
G.to_csv(HERE / 'generated_pose_vs_pca.csv', index=False)

out = []
for d in ['L', 'R', 'FL', 'FR', 'BL', 'BR']:
    x = G[G.dir == d]; e = x.dropna(subset=['expected_real_deg'])
    out.append(dict(command=d, rollouts=len(x), commanded_abs_yaw=CMD[d][2],
                    realised_yaw_toward=round(float(x.real_abs_g1_toward.median()), 3), ci_yaw=boot_med(x.real_abs_g1_toward),
                    realised_g0=round(float(x.g0.median()), 3),
                    gen_deg_per_chunk=round(float(x.toward.median()), 2), ci_gen=boot_med(x.toward),
                    matched=len(e), real_expected_deg=round(float(e.expected_real_deg.median()), 2) if len(e) else np.nan,
                    gen_minus_real=round(float(e.shortfall.median()), 2) if len(e) else np.nan, ci_diff=boot_med(e.shortfall) if len(e) else None,
                    gen_deg_per_unit_pca=round(float((x.toward / x.real_abs_g1_toward.clip(lower=1e-3)).median()), 2)))
S = pd.DataFrame(out); S.to_csv(HERE / 'generated_vs_real_summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(REF.to_string(index=False)); print(); print(S.to_string(index=False))
