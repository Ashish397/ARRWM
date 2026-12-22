#!/usr/bin/env python3
"""95% confidence intervals by resampling whole clips (chunks within a clip are not independent),
and the paired difference optical flow - PCA. Run amplitude_trend.py first."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "hand_labels_vs_measures.csv")
AX = {"throttle": [("Optical flow", "flow_fwd"), ("SIFT", "sift_fwd"), ("Wheel speed", "wheel"), ("PCA", "pca_fwd")],
      "yaw": [("Optical flow", "flow_yaw"), ("SIFT", "sift_yaw"), ("Gyro", "gyro"), ("Wheel difference", "wheel_turn"),
              ("PCA", "pca_yaw")]}
B = 2000
rng = np.random.default_rng(0)
clips = D["clip"].unique()
idx = {c: np.flatnonzero(D["clip"].values == c) for c in clips}
draws = [np.concatenate([idx[c] for c in rng.choice(clips, len(clips))]) for _ in range(B)]


def stats_for(sub, ax, col, s):
    h = (np.sign(sub[ax]) * sub[ax + "_rating"]).values
    x = s * sub[col].values
    mv = np.isfinite(h) & np.isfinite(x) & (h != 0)
    return (100 * np.mean(np.sign(x[mv]) == np.sign(h[mv])),
            stats.spearmanr(np.abs(h[mv]), np.abs(x[mv]))[0])


rows = []
for ax, ms in AX.items():
    mv0 = D[D[ax] != 0]
    est, boot = {}, {}
    for name, col in ms:
        k = mv0[col].notna()
        s = np.sign(stats.pearsonr(mv0[ax][k], mv0[col][k])[0])
        est[name] = stats_for(D, ax, col, s)
        boot[name] = np.array([stats_for(D.iloc[d], ax, col, s) for d in draws])
    for name, _ in ms:
        lo, hi = np.percentile(boot[name], [2.5, 97.5], axis=0)
        rows.append(dict(axis=ax, measure=name, sign_agreement=est[name][0], sign_lo=lo[0], sign_hi=hi[0],
                         size_spearman=est[name][1], size_lo=lo[1], size_hi=hi[1]))
    d = boot["Optical flow"] - boot["PCA"]
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    rows.append(dict(axis=ax, measure="Flow minus PCA", sign_agreement=est["Optical flow"][0] - est["PCA"][0], sign_lo=lo[0],
                     sign_hi=hi[0], size_spearman=est["Optical flow"][1] - est["PCA"][1], size_lo=lo[1], size_hi=hi[1],
                     share_flow_not_better_sign=np.mean(d[:, 0] <= 0), share_flow_not_better_size=np.mean(d[:, 1] <= 0)))
T = pd.DataFrame(rows)
T.to_csv(HERE / "hand_label_bootstrap_ci.csv", index=False)
print(T.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
